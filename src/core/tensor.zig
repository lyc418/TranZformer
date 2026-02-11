const std = @import("std");
const dtype_mod = @import("dtype.zig");
const DType = dtype_mod.DType;
const Device = dtype_mod.Device;
const calculateBytes = dtype_mod.calculateBytes;

pub const MAX_DIMS: usize = 8;

pub const Tensor = struct {
	data: []u8,
	shape: [MAX_DIMS]usize,
	strides: [MAX_DIMS]usize,
	ndim: usize,
	dtype: DType,
	device: Device,
	owns_data: bool,

	pub fn init(allocator: std.mem.Allocator, shape: []const usize, dt: DType, dev: Device) !Tensor {
		std.debug.assert(shape.len <= MAX_DIMS);

		var tensor: Tensor = undefined;
		tensor.ndim = shape.len;
		tensor.dtype = dt;
		tensor.device = dev;
		tensor.owns_data = true;

		var total_elements: usize = 1;
		for (shape, 0..) |dim, i| {
			tensor.shape[i] = dim;
			total_elements *= dim;
		}

		tensor.strides[tensor.ndim - 1] = 1;
		var i: usize = tensor.ndim - 1;
		while (i > 0) : (i -= 1) {
			tensor.strides[i - 1] = tensor.strides[i] * tensor.shape[i];
		}

		const num_bytes = calculateBytes(dt, total_elements);

		if (dev == .cuda) {
			return error.CudaNotImplemented;
		}

		tensor.data = try allocator.alloc(u8, num_bytes);
		@memset(tensor.data, 0);

		return tensor;
	}

	pub fn deinit(self: *Tensor, allocator: std.mem.Allocator) void {
		if (self.owns_data and self.device == .cpu) {
			allocator.free(self.data);
		}
		self.data = &[_]u8{};
	}

	pub fn fromBuffer(buffer: []u8, shape: []const usize, dt: DType, dev: Device) Tensor {
		std.debug.assert(shape.len <= MAX_DIMS);

		var tensor: Tensor = undefined;
		tensor.data = buffer;
		tensor.ndim = shape.len;
		tensor.dtype = dt;
		tensor.device = dev;
		tensor.owns_data = false;

		for (shape, 0..) |dim, i| {
			tensor.shape[i] = dim;
		}

		tensor.strides[tensor.ndim - 1] = 1;
		var i: usize = tensor.ndim - 1;
		while (i > 0) : (i -= 1) {
			tensor.strides[i - 1] = tensor.strides[i] * tensor.shape[i];
		}

		return tensor;
	}

	pub fn numElements(self: *const Tensor) usize {
		var total: usize = 1;
		for (self.shape[0..self.ndim]) |dim| {
			total *= dim;
		}
		return total;
	}

	pub fn numBytes(self: *const Tensor) usize {
		return calculateBytes(self.dtype, self.numElements());
	}

	pub fn getShape(self: *const Tensor) []const usize {
		return self.shape[0..self.ndim];
	}

	pub fn view(self: *const Tensor, comptime T: type) []T {
		const elem_size = @sizeOf(T);
		const num_elems = self.data.len / elem_size;
		const ptr: [*]T = @ptrCast(@alignCast(self.data.ptr));
		return ptr[0..num_elems];
	}

	pub fn viewMut(self: *Tensor, comptime T: type) []T {
		const elem_size = @sizeOf(T);
		const num_elems = self.data.len / elem_size;
		const ptr: [*]T = @ptrCast(@alignCast(self.data.ptr));
		return ptr[0..num_elems];
	}

	pub fn reshape(self: *Tensor, new_shape: []const usize) !void {
		var new_total: usize = 1;
		for (new_shape) |dim| {
			new_total *= dim;
		}

		if (new_total != self.numElements()) {
			return error.ShapeMismatch;
		}

		std.debug.assert(new_shape.len <= MAX_DIMS);
		self.ndim = new_shape.len;
		for (new_shape, 0..) |dim, i| {
			self.shape[i] = dim;
		}

		self.strides[self.ndim - 1] = 1;
		var i: usize = self.ndim - 1;
		while (i > 0) : (i -= 1) {
			self.strides[i - 1] = self.strides[i] * self.shape[i];
		}
	}

	pub fn fill(self: *Tensor, comptime T: type, value: T) void {
		const slice = self.viewMut(T);
		@memset(slice, value);
	}
};

test "tensor creation" {
	const allocator = std.testing.allocator;
	var tensor = try Tensor.init(allocator, &[_]usize{ 2, 3, 4 }, .f32, .cpu);
	defer tensor.deinit(allocator);

	try std.testing.expectEqual(@as(usize, 3), tensor.ndim);
	try std.testing.expectEqual(@as(usize, 2), tensor.shape[0]);
	try std.testing.expectEqual(@as(usize, 3), tensor.shape[1]);
	try std.testing.expectEqual(@as(usize, 4), tensor.shape[2]);
	try std.testing.expectEqual(@as(usize, 24), tensor.numElements());
}

test "tensor view" {
	const allocator = std.testing.allocator;
	var tensor = try Tensor.init(allocator, &[_]usize{4}, .f32, .cpu);
	defer tensor.deinit(allocator);

	var data = tensor.viewMut(f32);
	data[0] = 1.0;
	data[1] = 2.0;
	data[2] = 3.0;
	data[3] = 4.0;

	const read_data = tensor.view(f32);
	try std.testing.expectEqual(@as(f32, 1.0), read_data[0]);
	try std.testing.expectEqual(@as(f32, 4.0), read_data[3]);
}

test "tensor reshape" {
	const allocator = std.testing.allocator;
	var tensor = try Tensor.init(allocator, &[_]usize{ 2, 6 }, .f32, .cpu);
	defer tensor.deinit(allocator);

	try tensor.reshape(&[_]usize{ 3, 4 });
	try std.testing.expectEqual(@as(usize, 2), tensor.ndim);
	try std.testing.expectEqual(@as(usize, 3), tensor.shape[0]);
	try std.testing.expectEqual(@as(usize, 4), tensor.shape[1]);
}
