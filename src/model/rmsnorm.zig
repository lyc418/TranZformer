const std = @import("std");
const Tensor = @import("../core/tensor.zig").Tensor;

const VecLen = 8;
const Vec = @Vector(VecLen, f32);

pub fn rmsnorm(out: []f32, x: []const f32, weight: []const f32, eps: f32) void {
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

	const rms = 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(dim)) + eps);
	const rms_vec: Vec = @splat(rms);

	i = 0;
	while (i + VecLen <= dim) : (i += VecLen) {
		const x_vec: Vec = x[i..][0..VecLen].*;
		const w_vec: Vec = weight[i..][0..VecLen].*;
		out[i..][0..VecLen].* = x_vec * rms_vec * w_vec;
	}
	while (i < dim) : (i += 1)
		out[i] = x[i] * rms * weight[i];
}

pub fn rmsnormInplace(x: []f32, weight: []const f32, eps: f32) void {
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

	const rms = 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(dim)) + eps);
	const rms_vec: Vec = @splat(rms);

	i = 0;
	while (i + VecLen <= dim) : (i += VecLen) {
		const x_vec: Vec = x[i..][0..VecLen].*;
		const w_vec: Vec = weight[i..][0..VecLen].*;
		x[i..][0..VecLen].* = x_vec * rms_vec * w_vec;
	}
	while (i < dim) : (i += 1)
		x[i] = x[i] * rms * weight[i];
}

pub const RMSNorm = struct {
	weight: []const f32,
	eps: f32,

	pub fn forward(self: *const RMSNorm, out: []f32, x: []const f32) void {
		rmsnorm(out, x, self.weight, self.eps);
	}

	pub fn forwardInplace(self: *const RMSNorm, x: []f32) void {
		rmsnormInplace(x, self.weight, self.eps);
	}
};

test "rmsnorm basic" {
	var x = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
	const weight = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
	var out: [4]f32 = undefined;

	rmsnorm(&out, &x, &weight, 1e-5);

	const sum_sq = 1.0 + 4.0 + 9.0 + 16.0;
	const expected_rms = 1.0 / @sqrt(sum_sq / 4.0 + 1e-5);

	try std.testing.expectApproxEqAbs(x[0] * expected_rms, out[0], 1e-5);
	try std.testing.expectApproxEqAbs(x[1] * expected_rms, out[1], 1e-5);
}
