const std = @import("std");

pub const DType = enum(u32) {
	f32 = 0,
	f16 = 1,
	q4_0 = 2,
	q4_1 = 3,
	q5_0 = 6,
	q5_1 = 7,
	q8_0 = 8,
	q8_1 = 9,
	q2_k = 10,
	q3_k = 11,
	q4_k = 12,
	q5_k = 13,
	q6_k = 14,
	q8_k = 15,
	iq2_xxs = 16,
	iq2_xs = 17,
	iq3_xxs = 18,
	iq1_s = 19,
	iq4_nl = 20,
	iq3_s = 21,
	iq2_s = 22,
	iq4_xs = 23,
	i8 = 24,
	i16 = 25,
	i32 = 26,
	i64 = 27,
	f64 = 28,
	bf16 = 29,

	pub fn blockSize(self: DType) usize {
		return switch (self) {
			.f32, .f16, .f64, .bf16, .i8, .i16, .i32, .i64 => 1,
			.q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q8_1 => 32,
			.q2_k, .q3_k, .q4_k, .q5_k, .q6_k, .q8_k => 256,
			.iq2_xxs, .iq2_xs, .iq2_s => 256,
			.iq3_xxs, .iq3_s => 256,
			.iq1_s => 256,
			.iq4_nl, .iq4_xs => 32,
		};
	}

	pub fn bytesPerBlock(self: DType) usize {
		return switch (self) {
			.f32 => 4,
			.f16 => 2,
			.f64 => 8,
			.bf16 => 2,
			.i8 => 1,
			.i16 => 2,
			.i32 => 4,
			.i64 => 8,
			.q4_0 => 18,
			.q4_1 => 20,
			.q5_0 => 22,
			.q5_1 => 24,
			.q8_0 => 34,
			.q8_1 => 36,
			.q2_k => 84,
			.q3_k => 110,
			.q4_k => 144,
			.q5_k => 176,
			.q6_k => 210,
			.q8_k => 292,
			.iq2_xxs => 66,
			.iq2_xs => 74,
			.iq2_s => 82,
			.iq3_xxs => 98,
			.iq3_s => 110,
			.iq1_s => 50,
			.iq4_nl => 18,
			.iq4_xs => 36,
		};
	}

	pub fn isQuantized(self: DType) bool {
		return switch (self) {
			.f32, .f16, .f64, .bf16, .i8, .i16, .i32, .i64 => false,
			else => true,
		};
	}

	pub fn elemSize(self: DType) ?usize {
		return switch (self) {
			.f32 => 4,
			.f16 => 2,
			.f64 => 8,
			.bf16 => 2,
			.i8 => 1,
			.i16 => 2,
			.i32 => 4,
			.i64 => 8,
			else => null,
		};
	}

	pub fn name(self: DType) []const u8 {
		return switch (self) {
			.f32 => "f32",
			.f16 => "f16",
			.q4_0 => "q4_0",
			.q4_1 => "q4_1",
			.q5_0 => "q5_0",
			.q5_1 => "q5_1",
			.q8_0 => "q8_0",
			.q8_1 => "q8_1",
			.q2_k => "q2_k",
			.q3_k => "q3_k",
			.q4_k => "q4_k",
			.q5_k => "q5_k",
			.q6_k => "q6_k",
			.q8_k => "q8_k",
			.iq2_xxs => "iq2_xxs",
			.iq2_xs => "iq2_xs",
			.iq3_xxs => "iq3_xxs",
			.iq1_s => "iq1_s",
			.iq4_nl => "iq4_nl",
			.iq3_s => "iq3_s",
			.iq2_s => "iq2_s",
			.iq4_xs => "iq4_xs",
			.i8 => "i8",
			.i16 => "i16",
			.i32 => "i32",
			.i64 => "i64",
			.f64 => "f64",
			.bf16 => "bf16",
		};
	}
};

pub const Device = enum {
	cpu,
	cuda,
};

pub fn calculateBytes(dtype: DType, num_elements: usize) usize {
	const block_size = dtype.blockSize();
	const bytes_per_block = dtype.bytesPerBlock();
	const num_blocks = (num_elements + block_size - 1) / block_size;
	return num_blocks * bytes_per_block;
}

test "dtype sizes" {
	try std.testing.expectEqual(@as(usize, 4), DType.f32.bytesPerBlock());
	try std.testing.expectEqual(@as(usize, 2), DType.f16.bytesPerBlock());
	try std.testing.expectEqual(@as(usize, 18), DType.q4_0.bytesPerBlock());
	try std.testing.expectEqual(@as(usize, 144), DType.q4_k.bytesPerBlock());
}

test "block sizes" {
	try std.testing.expectEqual(@as(usize, 1), DType.f32.blockSize());
	try std.testing.expectEqual(@as(usize, 32), DType.q4_0.blockSize());
	try std.testing.expectEqual(@as(usize, 256), DType.q4_k.blockSize());
}

test "calculate bytes" {
	try std.testing.expectEqual(@as(usize, 400), calculateBytes(.f32, 100));
	try std.testing.expectEqual(@as(usize, 200), calculateBytes(.f16, 100));
	try std.testing.expectEqual(@as(usize, 72), calculateBytes(.q4_0, 100));
}
