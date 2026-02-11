const std = @import("std");
const GGUFParser = @import("../gguf/parser.zig").GGUFParser;
const LlamaConfig = @import("../gguf/parser.zig").LlamaConfig;
const RoPE = @import("rope.zig").RoPE;
const QuantizedKVCache = @import("quantized_kv_cache.zig").QuantizedKVCache;
const rmsnorm = @import("rmsnorm.zig");
const layers = @import("layers.zig");

pub const TransformerBlock = struct {
	attn_norm_weight: []const f32,
	ffn_norm_weight: []const f32,
	attention: layers.Attention,
	ffn: layers.FeedForward,

	attn_out: []f32,
	ffn_out: []f32,
	allocator: std.mem.Allocator,

	pub fn deinit(self: *TransformerBlock) void {
		self.allocator.free(self.attn_norm_weight);
		self.allocator.free(self.ffn_norm_weight);
		self.attention.deinit();
		self.ffn.deinit();
		self.allocator.free(self.attn_out);
		self.allocator.free(self.ffn_out);
	}

	pub fn forward(
		self: *TransformerBlock,
		x: []f32,
		rope: *const RoPE,
		k_data: []i8,
		v_data: []i8,
		k_scales: []f32,
		v_scales: []f32,
		pos: usize,
		eps: f32,
	) void {
		self.attention.forward(self.attn_out, x, self.attn_norm_weight, eps, rope, k_data, v_data, k_scales, v_scales, pos);
		layers.addInplace(x, self.attn_out);

		self.ffn.forward(self.ffn_out, x, self.ffn_norm_weight, eps);
		layers.addInplace(x, self.ffn_out);
	}
};

pub const LlamaModel = struct {
	config: LlamaConfig,
	tok_embeddings: []const f32,
	output_weight: []const f32,
	output_norm_weight: []const f32,
	blocks: []TransformerBlock,
	rope: RoPE,
	kv_cache: QuantizedKVCache,

	x_buf: []f32,
	logits: []f32,
	allocator: std.mem.Allocator,

	pub fn deinit(self: *LlamaModel) void {
		self.allocator.free(self.tok_embeddings);
		if (self.output_weight.ptr != self.tok_embeddings.ptr)
			self.allocator.free(self.output_weight);
		self.allocator.free(self.output_norm_weight);
		for (self.blocks) |*block|
			block.deinit();
		self.allocator.free(self.blocks);
		self.rope.deinit();
		self.kv_cache.deinit();
		self.allocator.free(self.x_buf);
		self.allocator.free(self.logits);
	}

	pub fn forward(self: *LlamaModel, token: u32, pos: usize) []f32 {
		const dim = self.config.dim;
		const vocab = self.config.vocab_size;

		for (0..dim) |i|
			self.x_buf[i] = self.tok_embeddings[token * dim + i];

		for (self.blocks, 0..) |*block, layer| {
			const k_data = self.kv_cache.getLayerKData(layer);
			const v_data = self.kv_cache.getLayerVData(layer);
			const k_scales = self.kv_cache.getLayerKScales(layer);
			const v_scales = self.kv_cache.getLayerVScales(layer);
			block.forward(self.x_buf, &self.rope, k_data, v_data, k_scales, v_scales, pos, self.config.norm_eps);
		}

		rmsnorm.rmsnormInplace(self.x_buf, self.output_norm_weight, self.config.norm_eps);
		layers.matmulTransB(self.logits, self.x_buf, self.output_weight, 1, vocab, dim);

		return self.logits;
	}

	pub fn reset(self: *LlamaModel) void {
		self.kv_cache.clear();
	}
};
