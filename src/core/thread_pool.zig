const std = @import("std");

pub const ThreadPool = struct {
	pub const num_workers = 8;

	workers: [num_workers]std.Thread = undefined,
	workers_started: bool = false,
	shared: Shared = .{},

	const Shared = struct {
		mutex: std.Thread.Mutex = .{},
		cond_start: std.Thread.Condition = .{},
		cond_done: std.Thread.Condition = .{},
		task_fn: ?*const fn (usize, usize, *anyopaque) void = null,
		task_ctx: ?*anyopaque = null,
		range_start: usize = 0,
		range_end: usize = 0,
		generation: u32 = 0,
		workers_completed: u32 = 0,
		shutdown: bool = false,
	};

	pub fn start(self: *ThreadPool) void {
		if (self.workers_started) return;
		for (0..num_workers) |i|
			self.workers[i] = std.Thread.spawn(.{}, workerMain, .{ &self.shared, i }) catch unreachable;
		self.workers_started = true;
	}

	pub fn deinit(self: *ThreadPool) void {
		if (!self.workers_started) return;
		{
			self.shared.mutex.lock();
			defer self.shared.mutex.unlock();
			self.shared.shutdown = true;
			self.shared.cond_start.broadcast();
		}
		for (&self.workers) |*w|
			w.join();
		self.workers_started = false;
	}

	pub fn parallelFor(
		self: *ThreadPool,
		range_start: usize,
		range_end: usize,
		ctx: anytype,
		comptime task_fn: fn (usize, usize, @TypeOf(ctx)) void,
	) void {
		self.start();
		if (range_end <= range_start) return;

		const range_size = range_end - range_start;
		if (range_size < num_workers * 4) {
			task_fn(range_start, range_end, ctx);
			return;
		}

		const Wrapper = struct {
			fn call(start_idx: usize, end_idx: usize, raw_ctx: *anyopaque) void {
				const typed_ctx: @TypeOf(ctx) = @ptrCast(@alignCast(raw_ctx));
				task_fn(start_idx, end_idx, typed_ctx);
			}
		};

		self.shared.mutex.lock();
		self.shared.task_fn = Wrapper.call;
		self.shared.task_ctx = @ptrCast(@constCast(ctx));
		self.shared.range_start = range_start;
		self.shared.range_end = range_end;
		self.shared.workers_completed = 0;
		self.shared.generation +%= 1;
		self.shared.cond_start.broadcast();

		while (self.shared.workers_completed < num_workers)
			self.shared.cond_done.wait(&self.shared.mutex);

		self.shared.task_fn = null;
		self.shared.mutex.unlock();
	}

	fn workerMain(shared: *Shared, worker_id: usize) void {
		var last_generation: u32 = 0;

		while (true) {
			var task_fn: *const fn (usize, usize, *anyopaque) void = undefined;
			var task_ctx: *anyopaque = undefined;
			var my_start: usize = undefined;
			var my_end: usize = undefined;

			{
				shared.mutex.lock();
				defer shared.mutex.unlock();

				while (shared.generation == last_generation and !shared.shutdown)
					shared.cond_start.wait(&shared.mutex);

				if (shared.shutdown) return;

				last_generation = shared.generation;
				task_fn = shared.task_fn.?;
				task_ctx = shared.task_ctx.?;

				const range_size = shared.range_end - shared.range_start;
				const chunk_size = (range_size + num_workers - 1) / num_workers;
				my_start = shared.range_start + worker_id * chunk_size;
				my_end = @min(my_start + chunk_size, shared.range_end);
			}

			if (my_start < my_end)
				task_fn(my_start, my_end, task_ctx);

			{
				shared.mutex.lock();
				defer shared.mutex.unlock();
				shared.workers_completed += 1;
				if (shared.workers_completed == num_workers)
					shared.cond_done.signal();
			}
		}
	}
};

var global_pool: ThreadPool = .{};
var global_pool_mutex: std.Thread.Mutex = .{};

pub fn getGlobalPool() *ThreadPool {
	return &global_pool;
}

pub fn shutdownGlobalPool() void {
	global_pool.deinit();
}

test "thread pool basic" {
	var pool = ThreadPool{};
	defer pool.deinit();

	var results: [100]u32 = undefined;
	@memset(&results, 0);

	const Ctx = struct { results: *[100]u32 };
	var ctx = Ctx{ .results = &results };

	pool.parallelFor(0, 100, &ctx, struct {
		fn work(start: usize, end: usize, c: *Ctx) void {
			for (start..end) |i|
				c.results[i] = @intCast(i * 2);
		}
	}.work);

	for (0..100) |i|
		try std.testing.expectEqual(@as(u32, @intCast(i * 2)), results[i]);
}

test "thread pool multiple calls" {
	var pool = ThreadPool{};
	defer pool.deinit();

	var sum: u64 = 0;
	var mutex = std.Thread.Mutex{};

	const Ctx = struct { sum: *u64, mutex: *std.Thread.Mutex };
	var ctx = Ctx{ .sum = &sum, .mutex = &mutex };

	for (0..10) |_| {
		pool.parallelFor(0, 1000, &ctx, struct {
			fn work(start: usize, end: usize, c: *Ctx) void {
				var local_sum: u64 = 0;
				for (start..end) |i|
					local_sum += i;
				c.mutex.lock();
				defer c.mutex.unlock();
				c.sum.* += local_sum;
			}
		}.work);
	}

	try std.testing.expectEqual(@as(u64, 4995000), sum);
}
