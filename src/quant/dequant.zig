const std = @import("std");
const DType = @import("../core/dtype.zig").DType;

pub fn dequantize(allocator: std.mem.Allocator, data: []const u8, dtype: DType, n_elements: usize) ![]f32 {
	const out = try allocator.alloc(f32, n_elements);
	errdefer allocator.free(out);

	switch (dtype) {
		.f32 => dequantizeF32(out, data, n_elements),
		.f16 => dequantizeF16(out, data, n_elements),
		.q8_0 => dequantizeQ8_0(out, data, n_elements),
		.q4_k => dequantizeQ4K(out, data, n_elements),
		.q6_k => dequantizeQ6K(out, data, n_elements),
		else => return error.UnsupportedDType,
	}

	return out;
}

fn dequantizeF32(out: []f32, data: []const u8, n_elements: usize) void {
	for (0..n_elements) |i| {
		const offset = i * 4;
		const bits = @as(u32, data[offset]) |
			(@as(u32, data[offset + 1]) << 8) |
			(@as(u32, data[offset + 2]) << 16) |
			(@as(u32, data[offset + 3]) << 24);
		out[i] = @bitCast(bits);
	}
}

fn dequantizeF16(out: []f32, data: []const u8, n_elements: usize) void {
	for (0..n_elements) |i|
		out[i] = fp16ToF32(data[i * 2 ..][0..2]);
}

fn dequantizeQ8_0(out: []f32, data: []const u8, n_elements: usize) void {
	const block_size: usize = 32;
	const n_blocks = (n_elements + block_size - 1) / block_size;

	var out_idx: usize = 0;

	for (0..n_blocks) |block_idx| {
		const block_start = block_idx * 34;
		if (block_start + 34 > data.len) break;

		const block = data[block_start..][0..34];

		const d = fp16ToF32(block[0..2]);

		for (0..block_size) |i| {
			if (out_idx >= n_elements) break;
			const q = @as(i8, @bitCast(block[2 + i]));
			out[out_idx] = @as(f32, @floatFromInt(q)) * d;
			out_idx += 1;
		}
	}
}

fn dequantizeQ4K(out: []f32, data: []const u8, n_elements: usize) void {
	const block_size: usize = 256;
	const n_blocks = (n_elements + block_size - 1) / block_size;

	var out_idx: usize = 0;

	for (0..n_blocks) |block_idx| {
		const block_start = block_idx * 144;
		if (block_start + 144 > data.len) break;

		const block = data[block_start..][0..144];

		const d = fp16ToF32(block[0..2]);
		const dmin = fp16ToF32(block[2..4]);

		const scales = block[4..16];
		const qs = block[16..144];

		var q_offset: usize = 0;

		for (0..4) |j| {
			const is1 = j * 2;
			const is2 = j * 2 + 1;

			const sc1 = getScaleK4(is1, scales);
			const m1 = getMinK4(is1, scales);
			const sc2 = getScaleK4(is2, scales);
			const m2 = getMinK4(is2, scales);

			const d1 = d * @as(f32, @floatFromInt(sc1));
			const dm1 = dmin * @as(f32, @floatFromInt(m1));
			const d2 = d * @as(f32, @floatFromInt(sc2));
			const dm2 = dmin * @as(f32, @floatFromInt(m2));

			for (0..32) |l| {
				if (out_idx >= n_elements) return;
				out[out_idx] = d1 * @as(f32, @floatFromInt(qs[q_offset + l] & 0x0F)) - dm1;
				out_idx += 1;
			}

			for (0..32) |l| {
				if (out_idx >= n_elements) return;
				out[out_idx] = d2 * @as(f32, @floatFromInt(qs[q_offset + l] >> 4)) - dm2;
				out_idx += 1;
			}

			q_offset += 32;
		}
	}
}

pub fn getScaleK4(j: usize, scales: []const u8) u8 {
	if (j < 4)
		return scales[j] & 63
	else
		return (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
}

pub fn getMinK4(j: usize, scales: []const u8) u8 {
	if (j < 4)
		return scales[j + 4] & 63
	else
		return (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
}

pub fn fp16ToF32(bytes: *const [2]u8) f32 {
	const h = @as(u16, bytes[0]) | (@as(u16, bytes[1]) << 8);

	const sign: u32 = @as(u32, h >> 15) << 31;
	const exp: u32 = (h >> 10) & 0x1F;
	const mant: u32 = h & 0x3FF;

	if (exp == 0) {
		if (mant == 0)
			return @bitCast(sign);
		const subnorm_value = @as(f32, @floatFromInt(mant)) * (1.0 / 16384.0) * (1.0 / 1024.0);
		if (sign != 0)
			return -subnorm_value;
		return subnorm_value;
	} else if (exp == 31) {
		if (mant == 0)
			return @bitCast(sign | 0x7F800000);
		return @bitCast(sign | 0x7FC00000);
	}

	const new_exp: u32 = exp + 127 - 15;
	return @bitCast(sign | (new_exp << 23) | (mant << 13));
}

fn dequantizeQ6K(out: []f32, data: []const u8, n_elements: usize) void {
	const block_size: usize = 256;
	const n_blocks = (n_elements + block_size - 1) / block_size;

	var out_idx: usize = 0;

	for (0..n_blocks) |block_idx| {
		const block_start = block_idx * 210;
		if (block_start + 210 > data.len) break;

		const block = data[block_start..][0..210];

		const d = fp16ToF32(block[208..210]);
		const ql = block[0..128];
		const qh = block[128..192];
		const sc = block[192..208];

		for (0..2) |seg| {
			const ql_off = seg * 64;
			const qh_off = seg * 32;
			const sc_off = seg * 8;

			for (0..32) |l| {
				if (out_idx + l + 96 >= n_elements) {
					if (out_idx + l < n_elements) {
						const is = l / 16;
						const q1 = @as(i8, @intCast((ql[ql_off + l] & 0x0F) | ((@as(u8, qh[qh_off + l]) & 0x03) << 4))) - 32;
						const sc0 = @as(i8, @bitCast(sc[sc_off + is + 0]));
						out[out_idx + l] = d * @as(f32, @floatFromInt(sc0)) * @as(f32, @floatFromInt(q1));
					}
					if (out_idx + l + 32 < n_elements) {
						const is = l / 16;
						const q2 = @as(i8, @intCast((ql[ql_off + l + 32] & 0x0F) | (((@as(u8, qh[qh_off + l]) >> 2) & 0x03) << 4))) - 32;
						const sc2 = @as(i8, @bitCast(sc[sc_off + is + 2]));
						out[out_idx + l + 32] = d * @as(f32, @floatFromInt(sc2)) * @as(f32, @floatFromInt(q2));
					}
					if (out_idx + l + 64 < n_elements) {
						const is = l / 16;
						const q3 = @as(i8, @intCast((ql[ql_off + l] >> 4) | (((@as(u8, qh[qh_off + l]) >> 4) & 0x03) << 4))) - 32;
						const sc4 = @as(i8, @bitCast(sc[sc_off + is + 4]));
						out[out_idx + l + 64] = d * @as(f32, @floatFromInt(sc4)) * @as(f32, @floatFromInt(q3));
					}
					continue;
				}

				const is = l / 16;
				const q1 = @as(i8, @intCast((ql[ql_off + l] & 0x0F) | ((@as(u8, qh[qh_off + l]) & 0x03) << 4))) - 32;
				const q2 = @as(i8, @intCast((ql[ql_off + l + 32] & 0x0F) | (((@as(u8, qh[qh_off + l]) >> 2) & 0x03) << 4))) - 32;
				const q3 = @as(i8, @intCast((ql[ql_off + l] >> 4) | (((@as(u8, qh[qh_off + l]) >> 4) & 0x03) << 4))) - 32;
				const q4 = @as(i8, @intCast((ql[ql_off + l + 32] >> 4) | (((@as(u8, qh[qh_off + l]) >> 6) & 0x03) << 4))) - 32;

				const sc0 = @as(i8, @bitCast(sc[sc_off + is + 0]));
				const sc2 = @as(i8, @bitCast(sc[sc_off + is + 2]));
				const sc4 = @as(i8, @bitCast(sc[sc_off + is + 4]));
				const sc6 = @as(i8, @bitCast(sc[sc_off + is + 6]));

				out[out_idx + l + 0] = d * @as(f32, @floatFromInt(sc0)) * @as(f32, @floatFromInt(q1));
				out[out_idx + l + 32] = d * @as(f32, @floatFromInt(sc2)) * @as(f32, @floatFromInt(q2));
				out[out_idx + l + 64] = d * @as(f32, @floatFromInt(sc4)) * @as(f32, @floatFromInt(q3));
				out[out_idx + l + 96] = d * @as(f32, @floatFromInt(sc6)) * @as(f32, @floatFromInt(q4));
			}
			out_idx += 128;
		}
	}
}
