const std = @import("std");

pub const RoPE = struct {
	cos_cache: []f32,
	sin_cache: []f32,
	head_dim: usize,
	max_seq_len: usize,
	allocator: std.mem.Allocator,

	pub fn init(allocator: std.mem.Allocator, head_dim: usize, max_seq_len: usize, theta: f32) !RoPE {
		const half_dim = head_dim / 2;
		const cache_size = max_seq_len * half_dim;

		const cos_cache = try allocator.alloc(f32, cache_size);
		const sin_cache = try allocator.alloc(f32, cache_size);

		for (0..max_seq_len) |pos| {
			for (0..half_dim) |i| {
				const freq = 1.0 / std.math.pow(f32, theta, @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(head_dim)));
				const angle = @as(f32, @floatFromInt(pos)) * freq;
				cos_cache[pos * half_dim + i] = @cos(angle);
				sin_cache[pos * half_dim + i] = @sin(angle);
			}
		}

		return RoPE{
			.cos_cache = cos_cache,
			.sin_cache = sin_cache,
			.head_dim = head_dim,
			.max_seq_len = max_seq_len,
			.allocator = allocator,
		};
	}

	pub fn deinit(self: *RoPE) void {
		self.allocator.free(self.cos_cache);
		self.allocator.free(self.sin_cache);
	}

	pub fn apply(self: *const RoPE, q: []f32, k: []f32, pos: usize, n_heads: usize, n_kv_heads: usize) void {
		const half_dim = self.head_dim / 2;
		const cos = self.cos_cache[pos * half_dim ..][0..half_dim];
		const sin = self.sin_cache[pos * half_dim ..][0..half_dim];

		for (0..n_heads) |h| {
			const q_head = q[h * self.head_dim ..][0..self.head_dim];
			applyRotation(q_head, cos, sin);
		}

		for (0..n_kv_heads) |h| {
			const k_head = k[h * self.head_dim ..][0..self.head_dim];
			applyRotation(k_head, cos, sin);
		}
	}

	pub fn applyToHead(self: *const RoPE, head: []f32, pos: usize) void {
		const half_dim = self.head_dim / 2;
		const cos = self.cos_cache[pos * half_dim ..][0..half_dim];
		const sin = self.sin_cache[pos * half_dim ..][0..half_dim];
		applyRotation(head, cos, sin);
	}
};

fn applyRotation(head: []f32, cos: []const f32, sin: []const f32) void {
	const half_dim = cos.len;

	for (0..half_dim) |i| {
		const x0 = head[2 * i];
		const x1 = head[2 * i + 1];
		head[2 * i] = x0 * cos[i] - x1 * sin[i];
		head[2 * i + 1] = x0 * sin[i] + x1 * cos[i];
	}
}

test "rope basic" {
	const allocator = std.testing.allocator;
	var rope = try RoPE.init(allocator, 4, 16, 10000.0);
	defer rope.deinit();

	var head = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
	rope.applyToHead(&head, 0);

	try std.testing.expectApproxEqAbs(@as(f32, 1.0), head[0], 1e-5);
	try std.testing.expectApproxEqAbs(@as(f32, 0.0), head[1], 1e-5);
}
