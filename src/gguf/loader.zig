const std = @import("std");
const parser_mod = @import("parser.zig");
const GGUFParser = parser_mod.GGUFParser;
const TensorInfo = parser_mod.TensorInfo;
const LlamaConfig = parser_mod.LlamaConfig;
const dtype_mod = @import("../core/dtype.zig");
const DType = dtype_mod.DType;
const dequant = @import("../quant/dequant.zig");
const QuantizedWeight = @import("../quant/quantized_weight.zig").QuantizedWeight;
const llama_mod = @import("../model/llama.zig");
const LlamaModel = llama_mod.LlamaModel;
const TransformerBlock = llama_mod.TransformerBlock;
const layers = @import("../model/layers.zig");
const RoPE = @import("../model/rope.zig").RoPE;
const QuantizedKVCache = @import("../model/quantized_kv_cache.zig").QuantizedKVCache;

pub const ModelLoader = struct {
	parser: *const GGUFParser,
	allocator: std.mem.Allocator,

	pub fn init(parser: *const GGUFParser, allocator: std.mem.Allocator) ModelLoader {
		return ModelLoader{
			.parser = parser,
			.allocator = allocator,
		};
	}

	pub fn loadLlamaModel(self: *ModelLoader, max_seq_len: usize) !LlamaModel {
		const config = try LlamaConfig.fromGGUF(self.parser);
		const head_dim = config.headDim();

		const tok_embeddings = try self.loadWeight("token_embd.weight");
		errdefer self.allocator.free(tok_embeddings);

		const output_weight = if (self.parser.tensor_infos.get("output.weight")) |_|
			try self.loadWeight("output.weight")
		else
			tok_embeddings;

		const output_norm_weight = try self.loadWeight("output_norm.weight");
		errdefer self.allocator.free(output_norm_weight);

		const blocks = try self.allocator.alloc(TransformerBlock, config.n_layers);
		errdefer self.allocator.free(blocks);

		for (0..config.n_layers) |layer|
			blocks[layer] = try self.loadTransformerBlock(layer, config, max_seq_len);

		var rope = try RoPE.init(self.allocator, head_dim, max_seq_len, config.rope_theta);
		errdefer rope.deinit();

		var kv_cache = try QuantizedKVCache.init(self.allocator, config.n_layers, max_seq_len, config.n_kv_heads, head_dim);
		errdefer kv_cache.deinit();

		const x_buf = try self.allocator.alloc(f32, config.dim);
		errdefer self.allocator.free(x_buf);

		const logits = try self.allocator.alloc(f32, config.vocab_size);
		errdefer self.allocator.free(logits);

		return LlamaModel{
			.config = config,
			.tok_embeddings = tok_embeddings,
			.output_weight = output_weight,
			.output_norm_weight = output_norm_weight,
			.blocks = blocks,
			.rope = rope,
			.kv_cache = kv_cache,
			.x_buf = x_buf,
			.logits = logits,
			.allocator = self.allocator,
		};
	}

	fn loadTransformerBlock(self: *ModelLoader, layer: usize, config: LlamaConfig, max_seq_len: usize) !TransformerBlock {
		var name_buf: [64]u8 = undefined;

		const attn_norm_weight = try self.loadLayerWeight(&name_buf, layer, "attn_norm.weight");
		errdefer self.allocator.free(attn_norm_weight);

		const ffn_norm_weight = try self.loadLayerWeight(&name_buf, layer, "ffn_norm.weight");
		errdefer self.allocator.free(ffn_norm_weight);

		const wq = try self.loadLayerQuantizedWeight(&name_buf, layer, "attn_q.weight");
		const wk = try self.loadLayerQuantizedWeight(&name_buf, layer, "attn_k.weight");
		const wv = try self.loadLayerQuantizedWeight(&name_buf, layer, "attn_v.weight");
		const wo = try self.loadLayerQuantizedWeight(&name_buf, layer, "attn_output.weight");

		var attention = try layers.Attention.init(
			self.allocator,
			wq,
			wk,
			wv,
			wo,
			config.dim,
			config.n_heads,
			config.n_kv_heads,
			max_seq_len,
		);
		errdefer attention.deinit();

		const w1 = try self.loadLayerQuantizedWeight(&name_buf, layer, "ffn_gate.weight");
		const w2 = try self.loadLayerQuantizedWeight(&name_buf, layer, "ffn_down.weight");
		const w3 = try self.loadLayerQuantizedWeight(&name_buf, layer, "ffn_up.weight");

		var ffn = try layers.FeedForward.init(
			self.allocator,
			w1,
			w2,
			w3,
			config.dim,
			config.hidden_dim,
		);
		errdefer ffn.deinit();

		const attn_out = try self.allocator.alloc(f32, config.dim);
		errdefer self.allocator.free(attn_out);

		const ffn_out = try self.allocator.alloc(f32, config.dim);
		errdefer self.allocator.free(ffn_out);

		return TransformerBlock{
			.attn_norm_weight = attn_norm_weight,
			.ffn_norm_weight = ffn_norm_weight,
			.attention = attention,
			.ffn = ffn,
			.attn_out = attn_out,
			.ffn_out = ffn_out,
			.allocator = self.allocator,
		};
	}

	fn loadWeight(self: *ModelLoader, name: []const u8) ![]f32 {
		const info = self.parser.tensor_infos.get(name) orelse return error.TensorNotFound;
		const data = self.parser.getTensorData(name) orelse return error.TensorDataNotFound;
		const n_elements = info.numElements();

		return dequant.dequantize(self.allocator, data, info.dtype, @intCast(n_elements));
	}

	fn loadLayerWeight(self: *ModelLoader, buf: []u8, layer: usize, suffix: []const u8) ![]f32 {
		const name = std.fmt.bufPrint(buf, "blk.{d}.{s}", .{ layer, suffix }) catch return error.NameTooLong;
		return self.loadWeight(name);
	}

	fn loadQuantizedWeight(self: *ModelLoader, name: []const u8) !QuantizedWeight {
		const info = self.parser.tensor_infos.get(name) orelse return error.TensorNotFound;
		const data = self.parser.getTensorData(name) orelse return error.TensorDataNotFound;

		const n_rows = if (info.ndim >= 2) info.dimensions[1] else 1;
		const n_cols = info.dimensions[0];

		return QuantizedWeight{
			.data = data,
			.dtype = info.dtype,
			.n_rows = @intCast(n_rows),
			.n_cols = @intCast(n_cols),
		};
	}

	fn loadLayerQuantizedWeight(self: *ModelLoader, buf: []u8, layer: usize, suffix: []const u8) !QuantizedWeight {
		const name = std.fmt.bufPrint(buf, "blk.{d}.{s}", .{ layer, suffix }) catch return error.NameTooLong;
		return self.loadQuantizedWeight(name);
	}
};
