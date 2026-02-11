const std = @import("std");
const dtype_mod = @import("dtype.zig");
const Device = dtype_mod.Device;

pub const Arena = struct {
	buffer: []u8,
	offset: usize,
	backing_allocator: std.mem.Allocator,

	pub fn init(backing_allocator: std.mem.Allocator, size: usize) !Arena {
		const buffer = try backing_allocator.alloc(u8, size);
		return Arena{
			.buffer = buffer,
			.offset = 0,
			.backing_allocator = backing_allocator,
		};
	}

	pub fn deinit(self: *Arena) void {
		self.backing_allocator.free(self.buffer);
		self.buffer = &[_]u8{};
		self.offset = 0;
	}

	pub fn alloc(self: *Arena, comptime T: type, n: usize) ![]T {
		const alignment = @alignOf(T);
		const aligned_offset = std.mem.alignForward(usize, self.offset, alignment);
		const byte_count = @sizeOf(T) * n;

		if (aligned_offset + byte_count > self.buffer.len) {
			return error.OutOfMemory;
		}

		const ptr: [*]T = @ptrCast(@alignCast(self.buffer.ptr + aligned_offset));
		self.offset = aligned_offset + byte_count;
		return ptr[0..n];
	}

	pub fn allocBytes(self: *Arena, n: usize, alignment: usize) ![]u8 {
		const aligned_offset = std.mem.alignForward(usize, self.offset, alignment);

		if (aligned_offset + n > self.buffer.len) {
			return error.OutOfMemory;
		}

		const result = self.buffer[aligned_offset .. aligned_offset + n];
		self.offset = aligned_offset + n;
		return result;
	}

	pub fn reset(self: *Arena) void {
		self.offset = 0;
	}

	pub fn bytesUsed(self: *const Arena) usize {
		return self.offset;
	}

	pub fn bytesRemaining(self: *const Arena) usize {
		return self.buffer.len - self.offset;
	}
};

pub const DeviceAllocator = struct {
	device: Device,
	cpu_allocator: std.mem.Allocator,

	pub fn init(device: Device, cpu_allocator: std.mem.Allocator) DeviceAllocator {
		return DeviceAllocator{
			.device = device,
			.cpu_allocator = cpu_allocator,
		};
	}

	pub fn alloc(self: *DeviceAllocator, size: usize) ![]u8 {
		switch (self.device) {
			.cpu => return try self.cpu_allocator.alloc(u8, size),
			.cuda => return error.CudaNotImplemented,
		}
	}

	pub fn free(self: *DeviceAllocator, ptr: []u8) void {
		switch (self.device) {
			.cpu => self.cpu_allocator.free(ptr),
			.cuda => {},
		}
	}
};

test "arena allocator" {
	const backing = std.testing.allocator;
	var arena = try Arena.init(backing, 1024);
	defer arena.deinit();

	const floats = try arena.alloc(f32, 10);
	try std.testing.expectEqual(@as(usize, 10), floats.len);

	const ints = try arena.alloc(i32, 5);
	try std.testing.expectEqual(@as(usize, 5), ints.len);

	arena.reset();
	try std.testing.expectEqual(@as(usize, 0), arena.bytesUsed());
}

test "device allocator cpu" {
	const backing = std.testing.allocator;
	var dev_alloc = DeviceAllocator.init(.cpu, backing);

	const ptr = try dev_alloc.alloc(100);
	defer dev_alloc.free(ptr);

	try std.testing.expectEqual(@as(usize, 100), ptr.len);
}
