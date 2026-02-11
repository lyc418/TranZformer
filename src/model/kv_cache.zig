const std = @import("std");

pub const KVCache = struct {
	k_cache: []f32,
	v_cache: []f32,
	n_layers: usize,
	max_seq_len: usize,
	kv_dim: usize,
	allocator: std.mem.Allocator,

	pub fn init(allocator: std.mem.Allocator, n_layers: usize, max_seq_len: usize, n_kv_heads: usize, head_dim: usize) !KVCache {
		const kv_dim = n_kv_heads * head_dim;
		const layer_cache_size = max_seq_len * kv_dim;
		const total_size = n_layers * layer_cache_size;

		const k_cache = try allocator.alloc(f32, total_size);
		const v_cache = try allocator.alloc(f32, total_size);

		@memset(k_cache, 0);
		@memset(v_cache, 0);

		return KVCache{
			.k_cache = k_cache,
			.v_cache = v_cache,
			.n_layers = n_layers,
			.max_seq_len = max_seq_len,
			.kv_dim = kv_dim,
			.allocator = allocator,
		};
	}

	pub fn deinit(self: *KVCache) void {
		self.allocator.free(self.k_cache);
		self.allocator.free(self.v_cache);
	}

	pub fn getLayerK(self: *KVCache, layer: usize) []f32 {
		const layer_size = self.max_seq_len * self.kv_dim;
		return self.k_cache[layer * layer_size ..][0..layer_size];
	}

	pub fn getLayerV(self: *KVCache, layer: usize) []f32 {
		const layer_size = self.max_seq_len * self.kv_dim;
		return self.v_cache[layer * layer_size ..][0..layer_size];
	}

	pub fn clear(self: *KVCache) void {
		@memset(self.k_cache, 0);
		@memset(self.v_cache, 0);
	}

	pub fn memoryUsageMB(n_layers: usize, max_seq_len: usize, n_kv_heads: usize, head_dim: usize) f32 {
		const kv_dim = n_kv_heads * head_dim;
		const total_floats = 2 * n_layers * max_seq_len * kv_dim;
		return @as(f32, @floatFromInt(total_floats * 4)) / (1024 * 1024);
	}
};

test "kv_cache basic" {
	const allocator = std.testing.allocator;
	var cache = try KVCache.init(allocator, 2, 16, 4, 64);
	defer cache.deinit();

	const k0 = cache.getLayerK(0);
	const k1 = cache.getLayerK(1);

	try std.testing.expect(k0.ptr != k1.ptr);
	try std.testing.expectEqual(@as(usize, 16 * 4 * 64), k0.len);
}
