const std = @import("std");
const GGUFParser = @import("gguf/parser.zig").GGUFParser;
const LlamaConfig = @import("gguf/parser.zig").LlamaConfig;
const ModelLoader = @import("gguf/loader.zig").ModelLoader;
const Tokenizer = @import("tokenizer/tokenizer.zig").Tokenizer;
const Sampler = @import("sampler/sampler.zig").Sampler;
const SamplerConfig = @import("sampler/sampler.zig").SamplerConfig;
const thread_pool = @import("core/thread_pool.zig");

const CliOptions = struct {
	model_path: ?[]const u8 = null,
	prompt: ?[]const u8 = null,
	interactive: bool = false,
	temperature: f32 = 0.7,
	top_p: f32 = 0.9,
	top_k: u32 = 40,
	repetition_penalty: f32 = 1.1,
	repetition_window: u32 = 64,
	max_tokens: usize = 200,
	max_seq_len: usize = 512,
	show_help: bool = false,
};

fn printUsage() void {
	std.debug.print(
		\\TranZformer - LLM Inference Engine
		\\
		\\Usage: tranzformer <model.gguf> [prompt] [options]
		\\       tranzformer <model.gguf> -i [options]  (interactive mode)
		\\
		\\Options:
		\\  -h, --help              Show this help message
		\\  -i, --interactive       Run in interactive mode
		\\  -t, --temp <float>      Temperature (default: 0.7)
		\\  -p, --top-p <float>     Top-p sampling (default: 0.9)
		\\  -k, --top-k <int>       Top-k sampling (default: 40)
		\\  -r, --repeat-penalty <float>  Repetition penalty (default: 1.1)
		\\  --repeat-window <int>   Repetition window size (default: 64)
		\\  -n, --max-tokens <int>  Max tokens to generate (default: 200)
		\\  --seq-len <int>         Max sequence length (default: 512)
		\\
		\\Examples:
		\\  tranzformer model.gguf "Hello, world"
		\\  tranzformer model.gguf "Write a poem" -t 1.0 -p 0.95
		\\  tranzformer model.gguf -i -t 0.8 -k 50
		\\
	, .{});
}

fn parseArgs(args: []const []const u8) CliOptions {
	var opts = CliOptions{};
	var i: usize = 1;

	while (i < args.len) : (i += 1) {
		const arg = args[i];

		if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
			opts.show_help = true;
			return opts;
		} else if (std.mem.eql(u8, arg, "-i") or std.mem.eql(u8, arg, "--interactive")) {
			opts.interactive = true;
		} else if (std.mem.eql(u8, arg, "-t") or std.mem.eql(u8, arg, "--temp")) {
			i += 1;
			if (i < args.len)
				opts.temperature = std.fmt.parseFloat(f32, args[i]) catch 0.7;
		} else if (std.mem.eql(u8, arg, "-p") or std.mem.eql(u8, arg, "--top-p")) {
			i += 1;
			if (i < args.len)
				opts.top_p = std.fmt.parseFloat(f32, args[i]) catch 0.9;
		} else if (std.mem.eql(u8, arg, "-k") or std.mem.eql(u8, arg, "--top-k")) {
			i += 1;
			if (i < args.len)
				opts.top_k = std.fmt.parseInt(u32, args[i], 10) catch 40;
		} else if (std.mem.eql(u8, arg, "-r") or std.mem.eql(u8, arg, "--repeat-penalty")) {
			i += 1;
			if (i < args.len)
				opts.repetition_penalty = std.fmt.parseFloat(f32, args[i]) catch 1.1;
		} else if (std.mem.eql(u8, arg, "--repeat-window")) {
			i += 1;
			if (i < args.len)
				opts.repetition_window = std.fmt.parseInt(u32, args[i], 10) catch 64;
		} else if (std.mem.eql(u8, arg, "-n") or std.mem.eql(u8, arg, "--max-tokens")) {
			i += 1;
			if (i < args.len)
				opts.max_tokens = std.fmt.parseInt(usize, args[i], 10) catch 200;
		} else if (std.mem.eql(u8, arg, "--seq-len")) {
			i += 1;
			if (i < args.len)
				opts.max_seq_len = std.fmt.parseInt(usize, args[i], 10) catch 512;
		} else if (arg.len > 0 and arg[0] != '-') {
			if (opts.model_path == null)
				opts.model_path = arg
			else if (opts.prompt == null)
				opts.prompt = arg;
		}
	}

	return opts;
}

pub fn main(init: std.process.Init.Minimal) !void {
	var gpa = std.heap.GeneralPurposeAllocator(.{}){};
	defer _ = gpa.deinit();
	const allocator = gpa.allocator();

	defer thread_pool.shutdownGlobalPool();

	var args_list = std.ArrayListUnmanaged([]const u8).empty;
	defer {
		for (args_list.items) |arg| allocator.free(arg);
		args_list.deinit(allocator);
	}

	var args_iter = init.args.iterate();
	while (args_iter.next()) |arg|
		try args_list.append(allocator, try allocator.dupe(u8, arg));
	const args = args_list.items;

	const opts = parseArgs(args);

	if (opts.show_help or opts.model_path == null) {
		printUsage();
		return;
	}

	const model_path = opts.model_path.?;
	std.debug.print("Loading model: {s}\n", .{model_path});

	var parser = try GGUFParser.init(allocator, model_path);
	defer parser.deinit();

	const config = try LlamaConfig.fromGGUF(&parser);
	std.debug.print("Model: {d} layers, {d} dim, {d} vocab\n", .{
		config.n_layers, config.dim, config.vocab_size,
	});

	std.debug.print("Loading tokenizer...\n", .{});
	var tokenizer = try Tokenizer.init(allocator, &parser);
	defer tokenizer.deinit();

	std.debug.print("Loading weights...\n", .{});
	var loader = ModelLoader.init(&parser, allocator);
	var model = try loader.loadLlamaModel(opts.max_seq_len);
	defer model.deinit();

	std.debug.print("Model loaded!\n\n", .{});

	const sampler_config = SamplerConfig{
		.temperature = opts.temperature,
		.top_p = opts.top_p,
		.top_k = opts.top_k,
		.repetition_penalty = opts.repetition_penalty,
		.repetition_window = opts.repetition_window,
	};
	var sampler = try Sampler.init(allocator, config.vocab_size, sampler_config);
	defer sampler.deinit();

	if (opts.interactive) {
		try interactiveMode(allocator, &model, &tokenizer, &sampler, opts.max_seq_len);
		return;
	}

	const prompt = opts.prompt orelse "Hello, I am";
	try generate(allocator, &model, &tokenizer, &sampler, prompt, opts.max_tokens, opts.max_seq_len);
}

fn generate(
	allocator: std.mem.Allocator,
	model: anytype,
	tokenizer: *const Tokenizer,
	sampler: *Sampler,
	prompt: []const u8,
	max_tokens: usize,
	max_seq_len: usize,
) !void {
	const tokens = try tokenizer.encode(allocator, prompt, true);
	defer allocator.free(tokens);

	std.debug.print("{s}", .{prompt});

	const start_time = std.time.Instant.now() catch null;

	var pos: usize = 0;
	for (tokens[0 .. tokens.len - 1]) |token| {
		_ = model.forward(token, pos);
		pos += 1;
	}

	const prefill_time = std.time.Instant.now() catch null;

	var logits = model.forward(tokens[tokens.len - 1], pos);
	pos += 1;

	var generated: usize = 0;
	while (generated < max_tokens and pos < max_seq_len) {
		const next_token = sampler.sample(logits);
		if (next_token == tokenizer.eos_id)
			break;

		if (tokenizer.getToken(next_token)) |token_str| {
			var buf: [64]u8 = undefined;
			const decoded = decodeToken(token_str, &buf);
			std.debug.print("{s}", .{decoded});
		}

		logits = model.forward(next_token, pos);
		pos += 1;
		generated += 1;
	}

	const end_time = std.time.Instant.now() catch null;

	if (start_time != null and prefill_time != null and end_time != null) {
		const prefill_ns = prefill_time.?.since(start_time.?);
		const decode_ns = end_time.?.since(prefill_time.?);
		const total_ns = end_time.?.since(start_time.?);

		const prefill_ms = @as(f64, @floatFromInt(prefill_ns)) / 1_000_000.0;
		const decode_ms = @as(f64, @floatFromInt(decode_ns)) / 1_000_000.0;
		const total_ms = @as(f64, @floatFromInt(total_ns)) / 1_000_000.0;
		const tps = if (decode_ms > 0) @as(f64, @floatFromInt(generated)) / (decode_ms / 1000.0) else 0;

		std.debug.print("\n\n[{d} prompt, {d} gen in {d:.1}ms | prefill: {d:.1}ms, decode: {d:.1}ms | {d:.1} tok/s]\n", .{
			tokens.len, generated, total_ms, prefill_ms, decode_ms, tps,
		});
	}
}

fn decodeToken(token: []const u8, buf: []u8) []const u8 {
	if (token.len > 3 and token[0] == '<' and token[1] == '0' and token[2] == 'x') {
		if (std.fmt.parseInt(u8, token[3 .. token.len - 1], 16)) |byte| {
			buf[0] = byte;
			return buf[0..1];
		} else |_| {
			return token;
		}
	}

	if (token.len >= 3 and token[0] == 0xe2 and token[1] == 0x96 and token[2] == 0x81) { // '▁'
		buf[0] = ' ';
		const rest = token[3..];
		@memcpy(buf[1 .. 1 + rest.len], rest);
		return buf[0 .. 1 + rest.len];
	}

	return token;
}

fn interactiveMode(
	allocator: std.mem.Allocator,
	model: anytype,
	tokenizer: *const Tokenizer,
	sampler: *Sampler,
	max_seq_len: usize,
) !void {
	const stdin = std.posix.STDIN_FILENO;
	var buf: [1024]u8 = undefined;

	std.debug.print("Interactive mode. Type 'quit' to exit.\n\n", .{});

	while (true) {
		std.debug.print("> ", .{});

		var len: usize = 0;
		while (len < buf.len - 1) {
			var read_buf: [1]u8 = undefined;
			const n = std.posix.read(stdin, &read_buf) catch break;
			if (n == 0) return;
			if (read_buf[0] == '\n') break;
			buf[len] = read_buf[0];
			len += 1;
		}

		const line = buf[0..len];
		if (std.mem.eql(u8, line, "quit")) break;
		if (line.len == 0) continue;

		model.reset();
		try generate(allocator, model, tokenizer, sampler, line, 128, max_seq_len);
		std.debug.print("\n", .{});
	}
}

test {
	_ = @import("core/dtype.zig");
	_ = @import("core/tensor.zig");
	_ = @import("core/allocator.zig");
	_ = @import("model/rmsnorm.zig");
	_ = @import("model/rope.zig");
	_ = @import("model/layers.zig");
	_ = @import("model/kv_cache.zig");
}
