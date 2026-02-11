const std = @import("std");

pub const QuantizedKVCache = struct {
	k_data: []i8,
	v_data: []i8,
	k_scales: []f32,
	v_scales: []f32,
	n_layers: usize,
	max_seq_len: usize,
	n_kv_heads: usize,
	head_dim: usize,
	kv_dim: usize,
	allocator: std.mem.Allocator,

	pub fn init(
		allocator: std.mem.Allocator,
		n_layers: usize,
		max_seq_len: usize,
		n_kv_heads: usize,
		head_dim: usize,
	) !QuantizedKVCache {
		const kv_dim = n_kv_heads * head_dim;
		const layer_data_size = max_seq_len * kv_dim;
		const total_data_size = n_layers * layer_data_size;

		const layer_scale_size = max_seq_len * n_kv_heads;
		const total_scale_size = n_layers * layer_scale_size;

		const k_data = try allocator.alloc(i8, total_data_size);
		errdefer allocator.free(k_data);
		const v_data = try allocator.alloc(i8, total_data_size);
		errdefer allocator.free(v_data);
		const k_scales = try allocator.alloc(f32, total_scale_size);
		errdefer allocator.free(k_scales);
		const v_scales = try allocator.alloc(f32, total_scale_size);

		@memset(k_data, 0);
		@memset(v_data, 0);
		@memset(k_scales, 0);
		@memset(v_scales, 0);

		return QuantizedKVCache{
			.k_data = k_data,
			.v_data = v_data,
			.k_scales = k_scales,
			.v_scales = v_scales,
			.n_layers = n_layers,
			.max_seq_len = max_seq_len,
			.n_kv_heads = n_kv_heads,
			.head_dim = head_dim,
			.kv_dim = kv_dim,
			.allocator = allocator,
		};
	}

	pub fn deinit(self: *QuantizedKVCache) void {
		self.allocator.free(self.k_data);
		self.allocator.free(self.v_data);
		self.allocator.free(self.k_scales);
		self.allocator.free(self.v_scales);
	}

	pub fn getLayerKData(self: *QuantizedKVCache, layer: usize) []i8 {
		const layer_size = self.max_seq_len * self.kv_dim;
		return self.k_data[layer * layer_size ..][0..layer_size];
	}

	pub fn getLayerVData(self: *QuantizedKVCache, layer: usize) []i8 {
		const layer_size = self.max_seq_len * self.kv_dim;
		return self.v_data[layer * layer_size ..][0..layer_size];
	}

	pub fn getLayerKScales(self: *QuantizedKVCache, layer: usize) []f32 {
		const layer_size = self.max_seq_len * self.n_kv_heads;
		return self.k_scales[layer * layer_size ..][0..layer_size];
	}

	pub fn getLayerVScales(self: *QuantizedKVCache, layer: usize) []f32 {
		const layer_size = self.max_seq_len * self.n_kv_heads;
		return self.v_scales[layer * layer_size ..][0..layer_size];
	}

	pub fn clear(self: *QuantizedKVCache) void {
		@memset(self.k_data, 0);
		@memset(self.v_data, 0);
		@memset(self.k_scales, 0);
		@memset(self.v_scales, 0);
	}

	pub fn memoryUsageMB(n_layers: usize, max_seq_len: usize, n_kv_heads: usize, head_dim: usize) f32 {
		const kv_dim = n_kv_heads * head_dim;
		const data_bytes = 2 * n_layers * max_seq_len * kv_dim;
		const scale_bytes = 2 * n_layers * max_seq_len * n_kv_heads * 4;
		return @as(f32, @floatFromInt(data_bytes + scale_bytes)) / (1024 * 1024);
	}
};

pub fn quantizeToI8(dst: []i8, src: []const f32) f32 {
	const VecLen = 8;
	const Vec = @Vector(VecLen, f32);

	var max_abs: f32 = 0.0;
	var i: usize = 0;
	if (src.len >= VecLen) {
		var max_vec: Vec = @splat(0.0);
		while (i + VecLen <= src.len) : (i += VecLen) {
			const v: Vec = src[i..][0..VecLen].*;
			max_vec = @max(max_vec, @abs(v));
		}
		max_abs = @reduce(.Max, max_vec);
	}
	while (i < src.len) : (i += 1)
		max_abs = @max(max_abs, @abs(src[i]));

	const scale = if (max_abs > 0) max_abs / 127.0 else 1.0;
	const inv_scale = 127.0 / max_abs;

	i = 0;
	while (i < src.len) : (i += 1) {
		const scaled = src[i] * inv_scale;
		const clamped = @min(@max(scaled, -127.0), 127.0);
		dst[i] = @intFromFloat(clamped);
	}

	return scale;
}

pub fn dotProductQuantized(q: []const f32, k_data: []const i8, scale: f32) f32 {
	const VecLen = 8;
	const Vec = @Vector(VecLen, f32);

	var vec_sum: Vec = @splat(0.0);
	var i: usize = 0;

	while (i + VecLen <= q.len) : (i += VecLen) {
		const q_vec: Vec = q[i..][0..VecLen].*;

		var k_f32: [VecLen]f32 = undefined;
		inline for (0..VecLen) |j|
			k_f32[j] = @floatFromInt(k_data[i + j]);
		const k_vec: Vec = k_f32;

		vec_sum += q_vec * k_vec;
	}

	var sum: f32 = @reduce(.Add, vec_sum);

	while (i < q.len) : (i += 1)
		sum += q[i] * @as(f32, @floatFromInt(k_data[i]));

	return sum * scale;
}

pub fn setWeightedQuantized(out: []f32, v_data: []const i8, scale: f32, weight: f32) void {
	const VecLen = 8;
	const Vec = @Vector(VecLen, f32);

	const scaled_weight = weight * scale;
	const w_vec: Vec = @splat(scaled_weight);

	var i: usize = 0;

	while (i + VecLen <= out.len) : (i += VecLen) {
		var v_f32: [VecLen]f32 = undefined;
		inline for (0..VecLen) |j|
			v_f32[j] = @floatFromInt(v_data[i + j]);
		const v_vec: Vec = v_f32;

		out[i..][0..VecLen].* = v_vec * w_vec;
	}

	while (i < out.len) : (i += 1)
		out[i] = scaled_weight * @as(f32, @floatFromInt(v_data[i]));
}

pub fn accumulateWeightedQuantized(out: []f32, v_data: []const i8, scale: f32, weight: f32) void {
	const VecLen = 8;
	const Vec = @Vector(VecLen, f32);

	const scaled_weight = weight * scale;
	const w_vec: Vec = @splat(scaled_weight);

	var i: usize = 0;

	while (i + VecLen <= out.len) : (i += VecLen) {
		const out_vec: Vec = out[i..][0..VecLen].*;

		var v_f32: [VecLen]f32 = undefined;
		inline for (0..VecLen) |j|
			v_f32[j] = @floatFromInt(v_data[i + j]);
		const v_vec: Vec = v_f32;

		out[i..][0..VecLen].* = out_vec + v_vec * w_vec;
	}

	while (i < out.len) : (i += 1)
		out[i] += scaled_weight * @as(f32, @floatFromInt(v_data[i]));
}

test "quantize roundtrip" {
	const original = [_]f32{ 1.0, -0.5, 2.0, -1.5, 0.25, -0.125, 0.75, -0.375 };
	var quantized: [8]i8 = undefined;

	const scale = quantizeToI8(&quantized, &original);

	for (0..8) |i| {
		const dequant = @as(f32, @floatFromInt(quantized[i])) * scale;
		const error_abs = @abs(dequant - original[i]);
		try std.testing.expect(error_abs < 0.05);
	}
}

test "dot product quantized" {
	const q = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
	const k = [_]f32{ 0.5, -0.5, 0.25, -0.25 };

	var k_q: [4]i8 = undefined;
	const scale = quantizeToI8(&k_q, &k);

	const result = dotProductQuantized(&q, &k_q, scale);

	try std.testing.expectApproxEqAbs(@as(f32, -0.75), result, 0.1);
}
