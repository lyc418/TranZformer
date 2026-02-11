const std = @import("std");
const RoPE = @import("rope.zig").RoPE;
const QuantizedWeight = @import("../quant/quantized_weight.zig").QuantizedWeight;
const dequant = @import("../quant/dequant.zig");
const DType = @import("../core/dtype.zig").DType;
const thread_pool = @import("../core/thread_pool.zig");
const quantized_kv = @import("quantized_kv_cache.zig");

const VecLen = 8;
const Vec = @Vector(VecLen, f32);
const SIMDVecLen = 8;
const SIMDVec = @Vector(SIMDVecLen, f32);

pub fn computeRmsScale(x: []const f32, eps: f32) f32 {
	const dim = x.len;
	var vec_sum_sq: Vec = @splat(0.0);
	var i: usize = 0;

	while (i + VecLen <= dim) : (i += VecLen) {
		const v: Vec = x[i..][0..VecLen].*;
		vec_sum_sq += v * v;
	}
	var sum_sq: f32 = @reduce(.Add, vec_sum_sq);
	while (i < dim) : (i += 1)
		sum_sq += x[i] * x[i];

	return 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(dim)) + eps);
}

pub fn matmul(out: []f32, a: []const f32, b: []const f32, m: usize, n: usize, k: usize) void {
	if (n < 256 or m > 1) {
		matmulSingle(out, a, b, m, n, k);
		return;
	}

	const Context = struct {
		out: []f32,
		a: []const f32,
		b: []const f32,
		m: usize,
		n: usize,
		k: usize,
	};

	var ctx = Context{ .out = out, .a = a, .b = b, .m = m, .n = n, .k = k };

	thread_pool.getGlobalPool().parallelFor(0, n, &ctx, struct {
		fn work(start_j: usize, end_j: usize, c: *Context) void {
			matmulWorker(c.out, c.a, c.b, c.m, c.n, c.k, start_j, end_j);
		}
	}.work);
}

fn matmulWorker(out: []f32, a: []const f32, b: []const f32, m: usize, n: usize, k: usize, start_j: usize, end_j: usize) void {
	for (0..m) |i| {
		for (start_j..end_j) |j| {
			var sum: f32 = 0.0;
			var l: usize = 0;
			while (l + 4 <= k) : (l += 4) {
				sum += a[i * k + l] * b[l * n + j];
				sum += a[i * k + l + 1] * b[(l + 1) * n + j];
				sum += a[i * k + l + 2] * b[(l + 2) * n + j];
				sum += a[i * k + l + 3] * b[(l + 3) * n + j];
			}
			while (l < k) : (l += 1)
				sum += a[i * k + l] * b[l * n + j];
			out[i * n + j] = sum;
		}
	}
}

fn matmulSingle(out: []f32, a: []const f32, b: []const f32, m: usize, n: usize, k: usize) void {
	for (0..m) |i| {
		for (0..n) |j| {
			var sum: f32 = 0.0;
			var l: usize = 0;
			while (l + 4 <= k) : (l += 4) {
				sum += a[i * k + l] * b[l * n + j];
				sum += a[i * k + l + 1] * b[(l + 1) * n + j];
				sum += a[i * k + l + 2] * b[(l + 2) * n + j];
				sum += a[i * k + l + 3] * b[(l + 3) * n + j];
			}
			while (l < k) : (l += 1)
				sum += a[i * k + l] * b[l * n + j];
			out[i * n + j] = sum;
		}
	}
}

pub fn matmulTransB(out: []f32, a: []const f32, b: []const f32, m: usize, n: usize, k: usize) void {
	if (n < 256 or m > 1) {
		matmulTransBSingle(out, a, b, m, n, k);
		return;
	}

	const Context = struct {
		out: []f32,
		a: []const f32,
		b: []const f32,
		m: usize,
		n: usize,
		k: usize,
	};

	var ctx = Context{ .out = out, .a = a, .b = b, .m = m, .n = n, .k = k };

	thread_pool.getGlobalPool().parallelFor(0, n, &ctx, struct {
		fn work(start_j: usize, end_j: usize, c: *Context) void {
			matmulTransBWorker(c.out, c.a, c.b, c.m, c.n, c.k, start_j, end_j);
		}
	}.work);
}

fn matmulTransBWorker(out: []f32, a: []const f32, b: []const f32, m: usize, n: usize, k: usize, start_j: usize, end_j: usize) void {
	for (0..m) |i| {
		const a_row = a[i * k ..][0..k];
		for (start_j..end_j) |j| {
			const col_offset = j * k;
			const b_col = b[col_offset..][0..k];

			var vec_sum: Vec = @splat(0.0);
			var l: usize = 0;

			while (l + VecLen <= k) : (l += VecLen) {
				const a_vec: Vec = a_row[l..][0..VecLen].*;
				const b_vec: Vec = b_col[l..][0..VecLen].*;
				vec_sum += a_vec * b_vec;
			}

			var sum: f32 = @reduce(.Add, vec_sum);

			while (l < k) : (l += 1)
				sum += a_row[l] * b_col[l];

			out[i * n + j] = sum;
		}
	}
}

fn matmulTransBSingle(out: []f32, a: []const f32, b: []const f32, m: usize, n: usize, k: usize) void {
	for (0..m) |i| {
		const a_row = a[i * k ..][0..k];
		for (0..n) |j| {
			const col_offset = j * k;
			const b_col = b[col_offset..][0..k];

			var vec_sum: Vec = @splat(0.0);
			var l: usize = 0;

			while (l + VecLen <= k) : (l += VecLen) {
				const a_vec: Vec = a_row[l..][0..VecLen].*;
				const b_vec: Vec = b_col[l..][0..VecLen].*;
				vec_sum += a_vec * b_vec;
			}

			var sum: f32 = @reduce(.Add, vec_sum);

			while (l < k) : (l += 1)
				sum += a_row[l] * b_col[l];

			out[i * n + j] = sum;
		}
	}
}

pub fn fusedRmsNormMatmulQuantizedWithScale(
	out: []f32,
	x: []const f32,
	norm_weight: []const f32,
	rms: f32,
	b: QuantizedWeight,
	n: usize,
	k: usize,
) void {
	if (n < 256) {
		fusedRmsNormMatmulQuantizedSingle(out, x, norm_weight, rms, b, n, k);
		return;
	}

	const Context = struct {
		out: []f32,
		x: []const f32,
		norm_weight: []const f32,
		rms: f32,
		b: QuantizedWeight,
		n: usize,
		k: usize,
	};

	var ctx = Context{
		.out = out,
		.x = x,
		.norm_weight = norm_weight,
		.rms = rms,
		.b = b,
		.n = n,
		.k = k,
	};

	thread_pool.getGlobalPool().parallelFor(0, n, &ctx, struct {
		fn work(start_j: usize, end_j: usize, c: *Context) void {
			for (start_j..end_j) |j|
				c.out[j] = c.rms * dotProductNormedQuantized(c.x, c.norm_weight, c.b, j, c.k);
		}
	}.work);
}

pub fn fusedRmsNormMatmulQuantized(
	out: []f32,
	x: []const f32,
	norm_weight: []const f32,
	b: QuantizedWeight,
	n: usize,
	k: usize,
	eps: f32,
) void {
	const rms = computeRmsScale(x, eps);
	fusedRmsNormMatmulQuantizedWithScale(out, x, norm_weight, rms, b, n, k);
}

fn fusedRmsNormMatmulQuantizedSingle(
	out: []f32,
	x: []const f32,
	norm_weight: []const f32,
	rms: f32,
	b: QuantizedWeight,
	n: usize,
	k: usize,
) void {
	for (0..n) |j|
		out[j] = rms * dotProductNormedQuantized(x, norm_weight, b, j, k);
}

fn dotProductNormedQuantized(x: []const f32, norm_weight: []const f32, b: QuantizedWeight, row: usize, k: usize) f32 {
	return switch (b.dtype) {
		.q4_k => dotProductNormedQ4K(x, norm_weight, b.getRowBlocks(row), k),
		.q6_k => dotProductNormedQ6K(x, norm_weight, b.getRowBlocks(row), k),
		else => 0.0,
	};
}

fn dotProductNormedQ4K(x: []const f32, norm_weight: []const f32, b_blocks: []const u8, k: usize) f32 {
	const block_size: usize = 256;
	const bytes_per_block: usize = 144;
	const n_blocks = (k + block_size - 1) / block_size;

	var total_sum: f32 = 0.0;
	var a_idx: usize = 0;

	for (0..n_blocks) |block_idx| {
		const block_start = block_idx * bytes_per_block;
		if (block_start + bytes_per_block > b_blocks.len) break;

		const block = b_blocks[block_start..][0..bytes_per_block];

		const d = dequant.fp16ToF32(block[0..2]);
		const dmin = dequant.fp16ToF32(block[2..4]);
		const scales = block[4..16];
		const qs = block[16..144];

		var q_offset: usize = 0;

		for (0..4) |sb| {
			const is1 = sb * 2;
			const is2 = sb * 2 + 1;

			const sc1 = dequant.getScaleK4(is1, scales);
			const m1 = dequant.getMinK4(is1, scales);
			const sc2 = dequant.getScaleK4(is2, scales);
			const m2 = dequant.getMinK4(is2, scales);

			const d1 = d * @as(f32, @floatFromInt(sc1));
			const dm1 = dmin * @as(f32, @floatFromInt(m1));
			const d2 = d * @as(f32, @floatFromInt(sc2));
			const dm2 = dmin * @as(f32, @floatFromInt(m2));

			var vec_sum1: Vec = @splat(0.0);
			var l: usize = 0;
			while (l + VecLen <= 32) : (l += VecLen) {
				if (a_idx + l >= k) break;
				const x_vec: Vec = x[a_idx + l ..][0..VecLen].*;
				const w_vec: Vec = norm_weight[a_idx + l ..][0..VecLen].*;
				const xw_vec = x_vec * w_vec;

				var dequant_vec: [VecLen]f32 = undefined;
				inline for (0..VecLen) |vi| {
					const q: f32 = @floatFromInt(qs[q_offset + l + vi] & 0x0F);
					dequant_vec[vi] = d1 * q - dm1;
				}
				const b_vec: Vec = dequant_vec;
				vec_sum1 += xw_vec * b_vec;
			}
			total_sum += @reduce(.Add, vec_sum1);

			while (l < 32) : (l += 1) {
				if (a_idx + l >= k) break;
				const q: f32 = @floatFromInt(qs[q_offset + l] & 0x0F);
				total_sum += x[a_idx + l] * norm_weight[a_idx + l] * (d1 * q - dm1);
			}
			a_idx += 32;

			var vec_sum2: Vec = @splat(0.0);
			l = 0;
			while (l + VecLen <= 32) : (l += VecLen) {
				if (a_idx + l >= k) break;
				const x_vec: Vec = x[a_idx + l ..][0..VecLen].*;
				const w_vec: Vec = norm_weight[a_idx + l ..][0..VecLen].*;
				const xw_vec = x_vec * w_vec;

				var dequant_vec: [VecLen]f32 = undefined;
				inline for (0..VecLen) |vi| {
					const q: f32 = @floatFromInt(qs[q_offset + l + vi] >> 4);
					dequant_vec[vi] = d2 * q - dm2;
				}
				const b_vec: Vec = dequant_vec;
				vec_sum2 += xw_vec * b_vec;
			}
			total_sum += @reduce(.Add, vec_sum2);

			while (l < 32) : (l += 1) {
				if (a_idx + l >= k) break;
				const q: f32 = @floatFromInt(qs[q_offset + l] >> 4);
				total_sum += x[a_idx + l] * norm_weight[a_idx + l] * (d2 * q - dm2);
			}
			a_idx += 32;

			q_offset += 32;
		}
	}

	return total_sum;
}

fn dotProductNormedQ6K(x: []const f32, norm_weight: []const f32, b_blocks: []const u8, k: usize) f32 {
	const block_size: usize = 256;
	const bytes_per_block: usize = 210;
	const n_blocks = (k + block_size - 1) / block_size;

	var total_sum: f32 = 0.0;
	var a_idx: usize = 0;

	for (0..n_blocks) |block_idx| {
		const block_start = block_idx * bytes_per_block;
		if (block_start + bytes_per_block > b_blocks.len) break;

		const block = b_blocks[block_start..][0..bytes_per_block];

		const d = dequant.fp16ToF32(block[208..210]);
		const ql = block[0..128];
		const qh = block[128..192];
		const sc = block[192..208];

		for (0..2) |seg| {
			const ql_off = seg * 64;
			const qh_off = seg * 32;
			const sc_off = seg * 8;

			for (0..32) |l| {
				const is = l / 16;

				const q1_raw: u8 = (ql[ql_off + l] & 0x0F) | ((qh[qh_off + l] & 0x03) << 4);
				const q1 = @as(i8, @intCast(q1_raw)) - 32;
				const q2_raw: u8 = (ql[ql_off + l + 32] & 0x0F) | (((qh[qh_off + l] >> 2) & 0x03) << 4);
				const q2 = @as(i8, @intCast(q2_raw)) - 32;
				const q3_raw: u8 = (ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 0x03) << 4);
				const q3 = @as(i8, @intCast(q3_raw)) - 32;
				const q4_raw: u8 = (ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 0x03) << 4);
				const q4 = @as(i8, @intCast(q4_raw)) - 32;

				const sc0 = @as(i8, @bitCast(sc[sc_off + is + 0]));
				const sc2 = @as(i8, @bitCast(sc[sc_off + is + 2]));
				const sc4 = @as(i8, @bitCast(sc[sc_off + is + 4]));
				const sc6 = @as(i8, @bitCast(sc[sc_off + is + 6]));

				if (a_idx + l < k) {
					const w1 = d * @as(f32, @floatFromInt(sc0)) * @as(f32, @floatFromInt(q1));
					total_sum += x[a_idx + l] * norm_weight[a_idx + l] * w1;
				}
				if (a_idx + l + 32 < k) {
					const w2 = d * @as(f32, @floatFromInt(sc2)) * @as(f32, @floatFromInt(q2));
					total_sum += x[a_idx + l + 32] * norm_weight[a_idx + l + 32] * w2;
				}
				if (a_idx + l + 64 < k) {
					const w3 = d * @as(f32, @floatFromInt(sc4)) * @as(f32, @floatFromInt(q3));
					total_sum += x[a_idx + l + 64] * norm_weight[a_idx + l + 64] * w3;
				}
				if (a_idx + l + 96 < k) {
					const w4 = d * @as(f32, @floatFromInt(sc6)) * @as(f32, @floatFromInt(q4));
					total_sum += x[a_idx + l + 96] * norm_weight[a_idx + l + 96] * w4;
				}
			}
			a_idx += 128;
		}
	}

	return total_sum;
}

pub fn matmulTransBQuantized(out: []f32, a: []const f32, b: QuantizedWeight, m: usize, n: usize, k: usize) void {
	if (n < 256 or m > 1) {
		matmulTransBQuantizedSingle(out, a, b, m, n, k);
		return;
	}

	const Context = struct {
		out: []f32,
		a: []const f32,
		b: QuantizedWeight,
		m: usize,
		n: usize,
		k: usize,
	};

	var ctx = Context{ .out = out, .a = a, .b = b, .m = m, .n = n, .k = k };

	thread_pool.getGlobalPool().parallelFor(0, n, &ctx, struct {
		fn work(start_j: usize, end_j: usize, c: *Context) void {
			matmulTransBQuantizedWorker(c.out, c.a, c.b, c.m, c.n, c.k, start_j, end_j);
		}
	}.work);
}

fn matmulTransBQuantizedWorker(out: []f32, a: []const f32, b: QuantizedWeight, m: usize, n: usize, k: usize, start_j: usize, end_j: usize) void {
	for (0..m) |i| {
		const a_row = a[i * k ..][0..k];
		for (start_j..end_j) |j|
			out[i * n + j] = dotProductQuantized(a_row, b, j, k);
	}
}

fn matmulTransBQuantizedSingle(out: []f32, a: []const f32, b: QuantizedWeight, m: usize, n: usize, k: usize) void {
	for (0..m) |i| {
		const a_row = a[i * k ..][0..k];
		for (0..n) |j|
			out[i * n + j] = dotProductQuantized(a_row, b, j, k);
	}
}

fn dotProductQuantized(a: []const f32, b: QuantizedWeight, row: usize, k: usize) f32 {
	return switch (b.dtype) {
		.q4_k => dotProductQ4K(a, b.getRowBlocks(row), k),
		.q6_k => dotProductQ6K(a, b.getRowBlocks(row), k),
		else => 0.0,
	};
}

fn dotProductQ4K(a: []const f32, b_blocks: []const u8, k: usize) f32 {
	const block_size: usize = 256;
	const bytes_per_block: usize = 144;
	const n_blocks = (k + block_size - 1) / block_size;

	var total_sum: f32 = 0.0;
	var a_idx: usize = 0;

	for (0..n_blocks) |block_idx| {
		const block_start = block_idx * bytes_per_block;
		if (block_start + bytes_per_block > b_blocks.len) break;

		const block = b_blocks[block_start..][0..bytes_per_block];

		const d = dequant.fp16ToF32(block[0..2]);
		const dmin = dequant.fp16ToF32(block[2..4]);
		const scales = block[4..16];
		const qs = block[16..144];

		var q_offset: usize = 0;

		for (0..4) |sb| {
			const is1 = sb * 2;
			const is2 = sb * 2 + 1;

			const sc1 = dequant.getScaleK4(is1, scales);
			const m1 = dequant.getMinK4(is1, scales);
			const sc2 = dequant.getScaleK4(is2, scales);
			const m2 = dequant.getMinK4(is2, scales);

			const d1 = d * @as(f32, @floatFromInt(sc1));
			const dm1 = dmin * @as(f32, @floatFromInt(m1));
			const d2 = d * @as(f32, @floatFromInt(sc2));
			const dm2 = dmin * @as(f32, @floatFromInt(m2));

			var vec_sum1: Vec = @splat(0.0);
			var l: usize = 0;
			while (l + VecLen <= 32) : (l += VecLen) {
				if (a_idx + l >= k) break;
				const a_vec: Vec = a[a_idx + l ..][0..VecLen].*;

				var dequant_vec: [VecLen]f32 = undefined;
				inline for (0..VecLen) |vi| {
					const q: f32 = @floatFromInt(qs[q_offset + l + vi] & 0x0F);
					dequant_vec[vi] = d1 * q - dm1;
				}
				const b_vec: Vec = dequant_vec;
				vec_sum1 += a_vec * b_vec;
			}
			total_sum += @reduce(.Add, vec_sum1);

			while (l < 32) : (l += 1) {
				if (a_idx + l >= k) break;
				const q: f32 = @floatFromInt(qs[q_offset + l] & 0x0F);
				total_sum += a[a_idx + l] * (d1 * q - dm1);
			}
			a_idx += 32;

			var vec_sum2: Vec = @splat(0.0);
			l = 0;
			while (l + VecLen <= 32) : (l += VecLen) {
				if (a_idx + l >= k) break;
				const a_vec: Vec = a[a_idx + l ..][0..VecLen].*;

				var dequant_vec: [VecLen]f32 = undefined;
				inline for (0..VecLen) |vi| {
					const q: f32 = @floatFromInt(qs[q_offset + l + vi] >> 4);
					dequant_vec[vi] = d2 * q - dm2;
				}
				const b_vec: Vec = dequant_vec;
				vec_sum2 += a_vec * b_vec;
			}
			total_sum += @reduce(.Add, vec_sum2);

			while (l < 32) : (l += 1) {
				if (a_idx + l >= k) break;
				const q: f32 = @floatFromInt(qs[q_offset + l] >> 4);
				total_sum += a[a_idx + l] * (d2 * q - dm2);
			}
			a_idx += 32;

			q_offset += 32;
		}
	}

	return total_sum;
}

fn dotProductQ6K(a: []const f32, b_blocks: []const u8, k: usize) f32 {
	const block_size: usize = 256;
	const bytes_per_block: usize = 210;
	const n_blocks = (k + block_size - 1) / block_size;

	var total_sum: f32 = 0.0;
	var a_idx: usize = 0;

	for (0..n_blocks) |block_idx| {
		const block_start = block_idx * bytes_per_block;
		if (block_start + bytes_per_block > b_blocks.len) break;

		const block = b_blocks[block_start..][0..bytes_per_block];

		const d = dequant.fp16ToF32(block[208..210]);
		const ql = block[0..128];
		const qh = block[128..192];
		const sc = block[192..208];

		for (0..2) |seg| {
			const ql_off = seg * 64;
			const qh_off = seg * 32;
			const sc_off = seg * 8;

			for (0..32) |l| {
				const is = l / 16;

				const q1_raw: u8 = (ql[ql_off + l] & 0x0F) | ((qh[qh_off + l] & 0x03) << 4);
				const q1 = @as(i8, @intCast(q1_raw)) - 32;
				const q2_raw: u8 = (ql[ql_off + l + 32] & 0x0F) | (((qh[qh_off + l] >> 2) & 0x03) << 4);
				const q2 = @as(i8, @intCast(q2_raw)) - 32;
				const q3_raw: u8 = (ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 0x03) << 4);
				const q3 = @as(i8, @intCast(q3_raw)) - 32;
				const q4_raw: u8 = (ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 0x03) << 4);
				const q4 = @as(i8, @intCast(q4_raw)) - 32;

				const sc0 = @as(i8, @bitCast(sc[sc_off + is + 0]));
				const sc2 = @as(i8, @bitCast(sc[sc_off + is + 2]));
				const sc4 = @as(i8, @bitCast(sc[sc_off + is + 4]));
				const sc6 = @as(i8, @bitCast(sc[sc_off + is + 6]));

				if (a_idx + l < k)
					total_sum += a[a_idx + l] * (d * @as(f32, @floatFromInt(sc0)) * @as(f32, @floatFromInt(q1)));
				if (a_idx + l + 32 < k)
					total_sum += a[a_idx + l + 32] * (d * @as(f32, @floatFromInt(sc2)) * @as(f32, @floatFromInt(q2)));
				if (a_idx + l + 64 < k)
					total_sum += a[a_idx + l + 64] * (d * @as(f32, @floatFromInt(sc4)) * @as(f32, @floatFromInt(q3)));
				if (a_idx + l + 96 < k)
					total_sum += a[a_idx + l + 96] * (d * @as(f32, @floatFromInt(sc6)) * @as(f32, @floatFromInt(q4)));
			}
			a_idx += 128;
		}
	}

	return total_sum;
}

pub fn softmax(x: []f32) void {
	var max_val: f32 = x[0];
	var i: usize = 0;
	if (x.len >= SIMDVecLen) {
		var max_vec: SIMDVec = x[0..SIMDVecLen].*;
		i = SIMDVecLen;
		while (i + SIMDVecLen <= x.len) : (i += SIMDVecLen) {
			const v: SIMDVec = x[i..][0..SIMDVecLen].*;
			max_vec = @max(max_vec, v);
		}
		max_val = @reduce(.Max, max_vec);
	}
	while (i < x.len) : (i += 1) {
		if (x[i] > max_val) max_val = x[i];
	}

	const max_vec: SIMDVec = @splat(max_val);
	var sum_vec: SIMDVec = @splat(0.0);
	i = 0;
	while (i + SIMDVecLen <= x.len) : (i += SIMDVecLen) {
		const v: SIMDVec = x[i..][0..SIMDVecLen].*;
		const exp_v: SIMDVec = @exp(v - max_vec);
		x[i..][0..SIMDVecLen].* = exp_v;
		sum_vec += exp_v;
	}
	var sum: f32 = @reduce(.Add, sum_vec);
	while (i < x.len) : (i += 1) {
		x[i] = @exp(x[i] - max_val);
		sum += x[i];
	}

	const inv_sum: f32 = 1.0 / sum;
	const inv_sum_vec: SIMDVec = @splat(inv_sum);
	i = 0;
	while (i + SIMDVecLen <= x.len) : (i += SIMDVecLen) {
		const v: SIMDVec = x[i..][0..SIMDVecLen].*;
		x[i..][0..SIMDVecLen].* = v * inv_sum_vec;
	}
	while (i < x.len) : (i += 1)
		x[i] *= inv_sum;
}

pub fn silu(x: []f32) void {
	var i: usize = 0;
	while (i + SIMDVecLen <= x.len) : (i += SIMDVecLen) {
		const v: SIMDVec = x[i..][0..SIMDVecLen].*;
		const neg_v = -v;
		const exp_neg: SIMDVec = @exp(neg_v);
		const ones: SIMDVec = @splat(1.0);
		x[i..][0..SIMDVecLen].* = v / (ones + exp_neg);
	}
	while (i < x.len) : (i += 1)
		x[i] = x[i] / (1.0 + @exp(-x[i]));
}

pub fn elementwiseMul(out: []f32, a: []const f32, b: []const f32) void {
	var i: usize = 0;
	while (i + SIMDVecLen <= out.len) : (i += SIMDVecLen) {
		const a_vec: SIMDVec = a[i..][0..SIMDVecLen].*;
		const b_vec: SIMDVec = b[i..][0..SIMDVecLen].*;
		out[i..][0..SIMDVecLen].* = a_vec * b_vec;
	}
	while (i < out.len) : (i += 1)
		out[i] = a[i] * b[i];
}

pub fn add(out: []f32, a: []const f32, b: []const f32) void {
	var i: usize = 0;
	while (i + SIMDVecLen <= out.len) : (i += SIMDVecLen) {
		const a_vec: SIMDVec = a[i..][0..SIMDVecLen].*;
		const b_vec: SIMDVec = b[i..][0..SIMDVecLen].*;
		out[i..][0..SIMDVecLen].* = a_vec + b_vec;
	}
	while (i < out.len) : (i += 1)
		out[i] = a[i] + b[i];
}

pub fn addInplace(a: []f32, b: []const f32) void {
	var i: usize = 0;
	while (i + SIMDVecLen <= a.len) : (i += SIMDVecLen) {
		const a_vec: SIMDVec = a[i..][0..SIMDVecLen].*;
		const b_vec: SIMDVec = b[i..][0..SIMDVecLen].*;
		a[i..][0..SIMDVecLen].* = a_vec + b_vec;
	}
	while (i < a.len) : (i += 1)
		a[i] += b[i];
}

pub const Attention = struct {
	wq: QuantizedWeight,
	wk: QuantizedWeight,
	wv: QuantizedWeight,
	wo: QuantizedWeight,
	dim: usize,
	n_heads: usize,
	n_kv_heads: usize,
	head_dim: usize,
	max_seq_len: usize,

	q_buf: []f32,
	k_buf: []f32,
	v_buf: []f32,
	attn_buf: []f32,
	out_buf: []f32,
	allocator: std.mem.Allocator,

	pub fn init(
		allocator: std.mem.Allocator,
		wq: QuantizedWeight,
		wk: QuantizedWeight,
		wv: QuantizedWeight,
		wo: QuantizedWeight,
		dim: usize,
		n_heads: usize,
		n_kv_heads: usize,
		max_seq_len: usize,
	) !Attention {
		const head_dim = dim / n_heads;

		return Attention{
			.wq = wq,
			.wk = wk,
			.wv = wv,
			.wo = wo,
			.dim = dim,
			.n_heads = n_heads,
			.n_kv_heads = n_kv_heads,
			.head_dim = head_dim,
			.max_seq_len = max_seq_len,
			.q_buf = try allocator.alloc(f32, n_heads * head_dim),
			.k_buf = try allocator.alloc(f32, n_kv_heads * head_dim),
			.v_buf = try allocator.alloc(f32, n_kv_heads * head_dim),
			.attn_buf = try allocator.alloc(f32, n_heads * max_seq_len),
			.out_buf = try allocator.alloc(f32, dim),
			.allocator = allocator,
		};
	}

	pub fn deinit(self: *Attention) void {
		self.allocator.free(self.q_buf);
		self.allocator.free(self.k_buf);
		self.allocator.free(self.v_buf);
		self.allocator.free(self.attn_buf);
		self.allocator.free(self.out_buf);
	}

	pub fn forward(
		self: *Attention,
		out: []f32,
		x: []const f32,
		norm_weight: []const f32,
		eps: f32,
		rope: *const RoPE,
		k_data: []i8,
		v_data: []i8,
		k_scales: []f32,
		v_scales: []f32,
		pos: usize,
	) void {
		const rms = computeRmsScale(x, eps);

		fusedRmsNormMatmulQuantizedWithScale(self.q_buf, x, norm_weight, rms, self.wq, self.n_heads * self.head_dim, self.dim);
		fusedRmsNormMatmulQuantizedWithScale(self.k_buf, x, norm_weight, rms, self.wk, self.n_kv_heads * self.head_dim, self.dim);
		fusedRmsNormMatmulQuantizedWithScale(self.v_buf, x, norm_weight, rms, self.wv, self.n_kv_heads * self.head_dim, self.dim);

		rope.apply(self.q_buf, self.k_buf, pos, self.n_heads, self.n_kv_heads);

		const kv_dim = self.n_kv_heads * self.head_dim;
		for (0..self.n_kv_heads) |kv_h| {
			const k_head = self.k_buf[kv_h * self.head_dim ..][0..self.head_dim];
			const v_head = self.v_buf[kv_h * self.head_dim ..][0..self.head_dim];
			const k_dst = k_data[pos * kv_dim + kv_h * self.head_dim ..][0..self.head_dim];
			const v_dst = v_data[pos * kv_dim + kv_h * self.head_dim ..][0..self.head_dim];

			k_scales[pos * self.n_kv_heads + kv_h] = quantized_kv.quantizeToI8(k_dst, k_head);
			v_scales[pos * self.n_kv_heads + kv_h] = quantized_kv.quantizeToI8(v_dst, v_head);
		}

		const kv_mul = self.n_heads / self.n_kv_heads;
		const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(self.head_dim)));

		@memset(self.out_buf, 0);

		for (0..self.n_heads) |h| {
			const q_head = self.q_buf[h * self.head_dim ..][0..self.head_dim];
			const kv_head = h / kv_mul;

			var attn_scores = self.attn_buf[h * self.max_seq_len ..][0 .. pos + 1];

			for (0..pos + 1) |t| {
				const k_head_data = k_data[t * kv_dim + kv_head * self.head_dim ..][0..self.head_dim];
				const k_scale = k_scales[t * self.n_kv_heads + kv_head];
				attn_scores[t] = quantized_kv.dotProductQuantized(q_head, k_head_data, k_scale) * scale;
			}

			softmax(attn_scores);

			const head_out = self.out_buf[h * self.head_dim ..][0..self.head_dim];
			for (0..pos + 1) |t| {
				const v_head_data = v_data[t * kv_dim + kv_head * self.head_dim ..][0..self.head_dim];
				const v_scale = v_scales[t * self.n_kv_heads + kv_head];
				quantized_kv.accumulateWeightedQuantized(head_out, v_head_data, v_scale, attn_scores[t]);
			}
		}

		matmulTransBQuantized(out, self.out_buf, self.wo, 1, self.dim, self.dim);
	}
};

pub const FeedForward = struct {
	w1: QuantizedWeight,
	w2: QuantizedWeight,
	w3: QuantizedWeight,
	dim: usize,
	hidden_dim: usize,

	gate_buf: []f32,
	up_buf: []f32,
	allocator: std.mem.Allocator,

	pub fn init(
		allocator: std.mem.Allocator,
		w1: QuantizedWeight,
		w2: QuantizedWeight,
		w3: QuantizedWeight,
		dim: usize,
		hidden_dim: usize,
	) !FeedForward {
		return FeedForward{
			.w1 = w1,
			.w2 = w2,
			.w3 = w3,
			.dim = dim,
			.hidden_dim = hidden_dim,
			.gate_buf = try allocator.alloc(f32, hidden_dim),
			.up_buf = try allocator.alloc(f32, hidden_dim),
			.allocator = allocator,
		};
	}

	pub fn deinit(self: *FeedForward) void {
		self.allocator.free(self.gate_buf);
		self.allocator.free(self.up_buf);
	}

	pub fn forward(self: *FeedForward, out: []f32, x: []const f32, norm_weight: []const f32, eps: f32) void {
		const rms = computeRmsScale(x, eps);

		fusedRmsNormMatmulQuantizedWithScale(self.gate_buf, x, norm_weight, rms, self.w1, self.hidden_dim, self.dim);
		fusedRmsNormMatmulQuantizedWithScale(self.up_buf, x, norm_weight, rms, self.w3, self.hidden_dim, self.dim);

		silu(self.gate_buf);
		elementwiseMul(self.gate_buf, self.gate_buf, self.up_buf);

		matmulTransBQuantized(out, self.gate_buf, self.w2, 1, self.dim, self.hidden_dim);
	}
};

test "matmul basic" {
	const a = [_]f32{ 1, 2, 3, 4 };
	const b = [_]f32{ 1, 0, 0, 1 };
	var out: [4]f32 = undefined;

	matmul(&out, &a, &b, 2, 2, 2);

	try std.testing.expectEqual(@as(f32, 1), out[0]);
	try std.testing.expectEqual(@as(f32, 2), out[1]);
	try std.testing.expectEqual(@as(f32, 3), out[2]);
	try std.testing.expectEqual(@as(f32, 4), out[3]);
}

test "softmax" {
	var x = [_]f32{ 1.0, 2.0, 3.0 };
	softmax(&x);

	var sum: f32 = 0;
	for (x) |val| sum += val;
	try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-5);
}
