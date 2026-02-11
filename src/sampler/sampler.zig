const std = @import("std");

pub const SamplerConfig = struct {
	temperature: f32 = 1.0,
	top_p: f32 = 0.9,
	top_k: u32 = 40,
	repetition_penalty: f32 = 1.1,
	repetition_window: usize = 64,
};

pub const Sampler = struct {
	config: SamplerConfig,
	prng: std.Random.DefaultPrng,
	prob_index: []ProbIndex,
	recent_tokens: []u32,
	recent_count: usize,
	allocator: std.mem.Allocator,

	const ProbIndex = struct {
		prob: f32,
		index: u32,
	};

	pub fn init(allocator: std.mem.Allocator, vocab_size: usize, config: SamplerConfig) !Sampler {
		const prob_index = try allocator.alloc(ProbIndex, vocab_size);
		const recent_tokens = try allocator.alloc(u32, config.repetition_window);

		var seed: u64 = 0;
		const ts = std.posix.clock_gettime(.REALTIME) catch null;
		if (ts) |t|
			seed = @bitCast(t.sec *% 1000000000 + t.nsec);

		return Sampler{
			.config = config,
			.prng = std.Random.DefaultPrng.init(seed),
			.prob_index = prob_index,
			.recent_tokens = recent_tokens,
			.recent_count = 0,
			.allocator = allocator,
		};
	}

	pub fn deinit(self: *Sampler) void {
		self.allocator.free(self.prob_index);
		self.allocator.free(self.recent_tokens);
	}

	pub fn reset(self: *Sampler) void {
		self.recent_count = 0;
	}

	fn addToken(self: *Sampler, token: u32) void {
		if (self.recent_count < self.recent_tokens.len) {
			self.recent_tokens[self.recent_count] = token;
			self.recent_count += 1;
		} else {
			for (0..self.recent_tokens.len - 1) |i|
				self.recent_tokens[i] = self.recent_tokens[i + 1];
			self.recent_tokens[self.recent_tokens.len - 1] = token;
		}
	}

	fn isInRecent(self: *const Sampler, token: u32) bool {
		for (self.recent_tokens[0..self.recent_count]) |t| {
			if (t == token) return true;
		}
		return false;
	}

	pub fn sample(self: *Sampler, logits: []f32) u32 {
		if (self.config.repetition_penalty != 1.0) {
			for (self.recent_tokens[0..self.recent_count]) |token| {
				if (token < logits.len) {
					if (logits[token] > 0)
						logits[token] /= self.config.repetition_penalty
					else
						logits[token] *= self.config.repetition_penalty;
				}
			}
		}

		var result: u32 = undefined;

		if (self.config.temperature == 0.0) {
			result = self.argmax(logits);
		} else {
			for (logits) |*l|
				l.* /= self.config.temperature;

			softmax(logits);

			for (0..logits.len) |i| {
				self.prob_index[i] = ProbIndex{
					.prob = logits[i],
					.index = @intCast(i),
				};
			}

			std.mem.sort(ProbIndex, self.prob_index[0..logits.len], {}, cmpProbDesc);

			var cutoff: usize = logits.len;

			if (self.config.top_k > 0 and self.config.top_k < logits.len)
				cutoff = self.config.top_k;

			if (self.config.top_p < 1.0) {
				var cumulative: f32 = 0.0;
				for (0..cutoff) |i| {
					cumulative += self.prob_index[i].prob;
					if (cumulative > self.config.top_p) {
						cutoff = i + 1;
						break;
					}
				}
			}

			var sum: f32 = 0.0;
			for (0..cutoff) |i|
				sum += self.prob_index[i].prob;

			const r = self.prng.random().float(f32) * sum;

			var cumulative: f32 = 0.0;
			for (0..cutoff) |i| {
				cumulative += self.prob_index[i].prob;
				if (cumulative > r) {
					result = self.prob_index[i].index;
					break;
				}
			} else {
				result = self.prob_index[0].index;
			}
		}

		self.addToken(result);
		return result;
	}

	fn argmax(self: *Sampler, logits: []f32) u32 {
		_ = self;
		var max_idx: u32 = 0;
		var max_val = logits[0];
		for (1..logits.len) |i| {
			if (logits[i] > max_val) {
				max_val = logits[i];
				max_idx = @intCast(i);
			}
		}
		return max_idx;
	}

	fn cmpProbDesc(context: void, a: ProbIndex, b: ProbIndex) bool {
		_ = context;
		return a.prob > b.prob;
	}
};

fn softmax(x: []f32) void {
	var max_val: f32 = x[0];
	for (x[1..]) |val| {
		if (val > max_val) max_val = val;
	}

	var sum: f32 = 0.0;
	for (x) |*val| {
		val.* = @exp(val.* - max_val);
		sum += val.*;
	}

	for (x) |*val|
		val.* /= sum;
}
