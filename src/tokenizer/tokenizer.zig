const std = @import("std");
const GGUFParser = @import("../gguf/parser.zig").GGUFParser;
const ArrayValue = @import("../gguf/parser.zig").ArrayValue;

pub const Tokenizer = struct {
	vocab: [][]const u8,
	scores: []f32,
	vocab_map: std.StringHashMapUnmanaged(u32),
	bos_id: u32,
	eos_id: u32,
	allocator: std.mem.Allocator,

	pub fn init(allocator: std.mem.Allocator, parser: *const GGUFParser) !Tokenizer {
		const vocab_size = parser.getU32("llama.vocab_size") orelse 32000;

		const tokens_val = parser.metadata.get("tokenizer.ggml.tokens") orelse return error.NoTokens;
		const tokens_arr = switch (tokens_val) {
			.array => |a| a,
			else => return error.InvalidTokensType,
		};

		const scores_val = parser.metadata.get("tokenizer.ggml.scores") orelse return error.NoScores;
		const scores_arr = switch (scores_val) {
			.array => |a| a,
			else => return error.InvalidScoresType,
		};

		const vocab = try allocator.alloc([]const u8, vocab_size);
		errdefer allocator.free(vocab);

		const scores = try allocator.alloc(f32, vocab_size);
		errdefer allocator.free(scores);

		var vocab_map = std.StringHashMapUnmanaged(u32).empty;
		errdefer vocab_map.deinit(allocator);

		var pos: usize = 0;
		for (0..vocab_size) |i| {
			const str_len = std.mem.readInt(u64, tokens_arr.data[pos..][0..8], .little);
			pos += 8;
			const token = tokens_arr.data[pos..][0..str_len];
			pos += str_len;
			vocab[i] = token;
			try vocab_map.put(allocator, token, @intCast(i));
		}

		pos = 0;
		for (0..vocab_size) |i| {
			const score_bits = std.mem.readInt(u32, scores_arr.data[pos..][0..4], .little);
			scores[i] = @bitCast(score_bits);
			pos += 4;
		}

		const bos_id = parser.getU32("tokenizer.ggml.bos_token_id") orelse 1;
		const eos_id = parser.getU32("tokenizer.ggml.eos_token_id") orelse 2;

		return Tokenizer{
			.vocab = vocab,
			.scores = scores,
			.vocab_map = vocab_map,
			.bos_id = bos_id,
			.eos_id = eos_id,
			.allocator = allocator,
		};
	}

	pub fn deinit(self: *Tokenizer) void {
		self.allocator.free(self.vocab);
		self.allocator.free(self.scores);
		self.vocab_map.deinit(self.allocator);
	}

	pub fn encode(self: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8, add_bos: bool) ![]u32 {
		var tokens = std.ArrayListUnmanaged(u32).empty;
		errdefer tokens.deinit(allocator);

		if (add_bos)
			try tokens.append(allocator, self.bos_id);

		var bytes = std.ArrayListUnmanaged(u8).empty;
		defer bytes.deinit(allocator);

		if (text.len > 0) {
			try bytes.append(allocator, 0xe2); // '▁'
			try bytes.append(allocator, 0x96);
			try bytes.append(allocator, 0x81);
		}

		for (text) |c| {
			if (c == ' ') {
				try bytes.append(allocator, 0xe2); // '▁'
				try bytes.append(allocator, 0x96);
				try bytes.append(allocator, 0x81);
			} else {
				try bytes.append(allocator, c);
			}
		}

		while (bytes.items.len > 0) {
			var best_len: usize = 0;
			var best_token: u32 = 0;

			var len: usize = @min(bytes.items.len, 64);
			while (len > 0) : (len -= 1) {
				if (self.vocab_map.get(bytes.items[0..len])) |token_id| {
					if (len > best_len) {
						best_len = len;
						best_token = token_id;
					}
					break;
				}
			}

			if (best_len == 0) {
				const byte_token = self.findByteToken(bytes.items[0]);
				if (byte_token) |bt|
					try tokens.append(allocator, bt);
				_ = bytes.orderedRemove(0);
			} else {
				try tokens.append(allocator, best_token);
				for (0..best_len) |_|
					_ = bytes.orderedRemove(0);
			}
		}

		return try tokens.toOwnedSlice(allocator);
	}

	fn findByteToken(self: *const Tokenizer, byte: u8) ?u32 {
		var buf: [8]u8 = undefined;
		const byte_str = std.fmt.bufPrint(&buf, "<0x{X:0>2}>", .{byte}) catch return null;
		return self.vocab_map.get(byte_str);
	}

	pub fn decode(self: *const Tokenizer, allocator: std.mem.Allocator, tokens: []const u32) ![]u8 {
		var result = std.ArrayListUnmanaged(u8).empty;
		errdefer result.deinit(allocator);

		for (tokens) |token_id| {
			if (token_id >= self.vocab.len) continue;
			const token = self.vocab[token_id];

			if (token.len > 3 and token[0] == '<' and token[1] == '0' and token[2] == 'x') {
				if (std.fmt.parseInt(u8, token[3 .. token.len - 1], 16)) |byte| {
					try result.append(allocator, byte);
				} else |_| {
					try result.appendSlice(allocator, token);
				}
			} else {
				var processed = token;
				if (processed.len > 0 and processed[0] == '\xe2' and processed.len >= 3) {
					if (processed[1] == '\x96' and processed[2] == '\x81') {
						try result.append(allocator, ' ');
						processed = processed[3..];
					}
				}
				try result.appendSlice(allocator, processed);
			}
		}

		return try result.toOwnedSlice(allocator);
	}

	pub fn getToken(self: *const Tokenizer, token_id: u32) ?[]const u8 {
		if (token_id >= self.vocab.len) return null;
		return self.vocab[token_id];
	}
};
