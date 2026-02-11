const std = @import("std");
const dtype_mod = @import("../core/dtype.zig");
const DType = dtype_mod.DType;
const c = @cImport({
	@cInclude("sys/stat.h");
	@cInclude("fcntl.h");
	@cInclude("unistd.h");
});

pub const GGUF_MAGIC: u32 = 0x46554747;
pub const GGUF_VERSION: u32 = 3;

pub const MetadataValueType = enum(u32) {
	uint8 = 0,
	int8 = 1,
	uint16 = 2,
	int16 = 3,
	uint32 = 4,
	int32 = 5,
	float32 = 6,
	bool_ = 7,
	string = 8,
	array = 9,
	uint64 = 10,
	int64 = 11,
	float64 = 12,
};

pub const MetadataValue = union(MetadataValueType) {
	uint8: u8,
	int8: i8,
	uint16: u16,
	int16: i16,
	uint32: u32,
	int32: i32,
	float32: f32,
	bool_: bool,
	string: []const u8,
	array: ArrayValue,
	uint64: u64,
	int64: i64,
	float64: f64,
};

pub const ArrayValue = struct {
	elem_type: MetadataValueType,
	data: []const u8,
	len: u64,
};

pub const TensorInfo = struct {
	name: []const u8,
	ndim: u32,
	dimensions: []const u64,
	dtype: DType,
	offset: u64,

	pub fn numElements(self: *const TensorInfo) u64 {
		var total: u64 = 1;
		for (self.dimensions) |dim| {
			total *= dim;
		}
		return total;
	}

	pub fn byteSize(self: *const TensorInfo) u64 {
		const elements = self.numElements();
		const block_size = self.dtype.blockSize();
		const bytes_per_block = self.dtype.bytesPerBlock();
		const num_blocks = (elements + block_size - 1) / block_size;
		return num_blocks * bytes_per_block;
	}
};

pub const Header = struct {
	magic: u32,
	version: u32,
	tensor_count: u64,
	metadata_kv_count: u64,
};

pub const GGUFParser = struct {
	data: []const u8,
	pos: usize,
	header: Header,
	metadata: std.StringHashMapUnmanaged(MetadataValue),
	tensor_infos: std.StringHashMapUnmanaged(TensorInfo),
	tensor_data_offset: usize,
	allocator: std.mem.Allocator,
	dimension_storage: std.ArrayListUnmanaged(u64),

	pub fn init(allocator: std.mem.Allocator, file_path: []const u8) !GGUFParser {
		const file_path_z = try allocator.dupeZ(u8, file_path);
		defer allocator.free(file_path_z);

		const fd = c.open(file_path_z.ptr, c.O_RDONLY);
		if (fd < 0) return error.OpenFailed;
		defer _ = c.close(fd);

		var stat: c.struct_stat = undefined;
		if (c.fstat(fd, &stat) < 0) return error.StatFailed;
		const file_size: usize = @intCast(stat.st_size);

		const data = try allocator.alloc(u8, file_size);
		errdefer allocator.free(data);

		var total_read: usize = 0;
		while (total_read < file_size) {
			const n = c.read(fd, data.ptr + total_read, file_size - total_read);
			if (n <= 0) break;
			total_read += @intCast(n);
		}

		if (total_read != file_size) {
			return error.IncompleteRead;
		}

		var parser = GGUFParser{
			.data = data,
			.pos = 0,
			.header = undefined,
			.metadata = .empty,
			.tensor_infos = .empty,
			.tensor_data_offset = 0,
			.allocator = allocator,
			.dimension_storage = .empty,
		};

		try parser.parse();
		return parser;
	}

	pub fn deinit(self: *GGUFParser) void {
		self.metadata.deinit(self.allocator);
		self.tensor_infos.deinit(self.allocator);
		self.dimension_storage.deinit(self.allocator);
		self.allocator.free(self.data);
	}

	fn parse(self: *GGUFParser) !void {
		try self.parseHeader();
		try self.parseMetadata();
		try self.parseTensorInfos();

		const alignment: usize = 32;
		self.tensor_data_offset = (self.pos + alignment - 1) & ~(alignment - 1);
	}

	fn parseHeader(self: *GGUFParser) !void {
		self.header.magic = self.readU32();
		if (self.header.magic != GGUF_MAGIC) {
			return error.InvalidMagic;
		}

		self.header.version = self.readU32();
		if (self.header.version < 2 or self.header.version > 3) {
			return error.UnsupportedVersion;
		}

		self.header.tensor_count = self.readU64();
		self.header.metadata_kv_count = self.readU64();
	}

	fn parseMetadata(self: *GGUFParser) !void {
		var i: u64 = 0;
		while (i < self.header.metadata_kv_count) : (i += 1) {
			const key = self.readString();
			const value_type: MetadataValueType = @enumFromInt(self.readU32());
			const value = try self.readMetadataValue(value_type);
			try self.metadata.put(self.allocator, key, value);
		}
	}

	fn parseTensorInfos(self: *GGUFParser) !void {
		const save_pos = self.pos;
		var total_dims: usize = 0;
		var i: u64 = 0;
		while (i < self.header.tensor_count) : (i += 1) {
			_ = self.readString();
			const ndim = self.readU32();
			total_dims += ndim;
			self.pos += ndim * 8 + 4 + 8;
		}
		self.pos = save_pos;

		try self.dimension_storage.ensureTotalCapacity(self.allocator, total_dims);

		i = 0;
		while (i < self.header.tensor_count) : (i += 1) {
			const name = self.readString();
			const ndim = self.readU32();

			const dim_start = self.dimension_storage.items.len;
			var j: u32 = 0;
			while (j < ndim) : (j += 1) {
				self.dimension_storage.appendAssumeCapacity(self.readU64());
			}

			const dtype_val = self.readU32();
			const dtype: DType = @enumFromInt(dtype_val);
			const offset = self.readU64();

			const info = TensorInfo{
				.name = name,
				.ndim = ndim,
				.dimensions = self.dimension_storage.items[dim_start .. dim_start + ndim],
				.dtype = dtype,
				.offset = offset,
			};

			try self.tensor_infos.put(self.allocator, name, info);
		}
	}

	fn readMetadataValue(self: *GGUFParser, value_type: MetadataValueType) !MetadataValue {
		return switch (value_type) {
			.uint8 => MetadataValue{ .uint8 = self.readU8() },
			.int8 => MetadataValue{ .int8 = @bitCast(self.readU8()) },
			.uint16 => MetadataValue{ .uint16 = self.readU16() },
			.int16 => MetadataValue{ .int16 = @bitCast(self.readU16()) },
			.uint32 => MetadataValue{ .uint32 = self.readU32() },
			.int32 => MetadataValue{ .int32 = @bitCast(self.readU32()) },
			.float32 => MetadataValue{ .float32 = @bitCast(self.readU32()) },
			.bool_ => MetadataValue{ .bool_ = self.readU8() != 0 },
			.string => MetadataValue{ .string = self.readString() },
			.array => blk: {
				const elem_type: MetadataValueType = @enumFromInt(self.readU32());
				const len = self.readU64();
				const array_start = self.pos;

				if (elem_type == .string) {
					var j: u64 = 0;
					while (j < len) : (j += 1) {
						const str_len = self.readU64();
						self.pos += @intCast(str_len);
					}
				} else {
					const elem_size = metadataElemSize(elem_type);
					self.pos += @intCast(len * elem_size);
				}

				const array_data = self.data[array_start..self.pos];
				break :blk MetadataValue{ .array = ArrayValue{
					.elem_type = elem_type,
					.data = array_data,
					.len = len,
				} };
			},
			.uint64 => MetadataValue{ .uint64 = self.readU64() },
			.int64 => MetadataValue{ .int64 = @bitCast(self.readU64()) },
			.float64 => MetadataValue{ .float64 = @bitCast(self.readU64()) },
		};
	}

	fn metadataElemSize(elem_type: MetadataValueType) usize {
		return switch (elem_type) {
			.uint8, .int8, .bool_ => 1,
			.uint16, .int16 => 2,
			.uint32, .int32, .float32 => 4,
			.uint64, .int64, .float64 => 8,
			.string, .array => 0,
		};
	}

	fn readU8(self: *GGUFParser) u8 {
		const val = self.data[self.pos];
		self.pos += 1;
		return val;
	}

	fn readU16(self: *GGUFParser) u16 {
		const bytes = self.data[self.pos..][0..2];
		self.pos += 2;
		return std.mem.readInt(u16, bytes, .little);
	}

	fn readU32(self: *GGUFParser) u32 {
		const bytes = self.data[self.pos..][0..4];
		self.pos += 4;
		return std.mem.readInt(u32, bytes, .little);
	}

	fn readU64(self: *GGUFParser) u64 {
		const bytes = self.data[self.pos..][0..8];
		self.pos += 8;
		return std.mem.readInt(u64, bytes, .little);
	}

	fn readString(self: *GGUFParser) []const u8 {
		const len = self.readU64();
		const str = self.data[self.pos .. self.pos + len];
		self.pos += len;
		return str;
	}

	pub fn getTensorData(self: *const GGUFParser, name: []const u8) ?[]const u8 {
		const info = self.tensor_infos.get(name) orelse return null;
		const start = self.tensor_data_offset + @as(usize, @intCast(info.offset));
		const size = @as(usize, @intCast(info.byteSize()));
		return self.data[start .. start + size];
	}

	pub fn getString(self: *const GGUFParser, key: []const u8) ?[]const u8 {
		const val = self.metadata.get(key) orelse return null;
		return switch (val) {
			.string => |s| s,
			else => null,
		};
	}

	pub fn getU32(self: *const GGUFParser, key: []const u8) ?u32 {
		const val = self.metadata.get(key) orelse return null;
		return switch (val) {
			.uint32 => |v| v,
			else => null,
		};
	}

	pub fn getU64(self: *const GGUFParser, key: []const u8) ?u64 {
		const val = self.metadata.get(key) orelse return null;
		return switch (val) {
			.uint64 => |v| v,
			else => null,
		};
	}

	pub fn getF32(self: *const GGUFParser, key: []const u8) ?f32 {
		const val = self.metadata.get(key) orelse return null;
		return switch (val) {
			.float32 => |v| v,
			else => null,
		};
	}
};

pub const LlamaConfig = struct {
	dim: usize,
	hidden_dim: usize,
	n_layers: usize,
	n_heads: usize,
	n_kv_heads: usize,
	vocab_size: usize,
	seq_len: usize,
	rope_theta: f32,
	norm_eps: f32,

	pub fn fromGGUF(parser: *const GGUFParser) !LlamaConfig {
		const arch = parser.getString("general.architecture") orelse "llama";
		_ = arch;

		return LlamaConfig{
			.dim = parser.getU32("llama.embedding_length") orelse 4096,
			.hidden_dim = parser.getU32("llama.feed_forward_length") orelse 11008,
			.n_layers = parser.getU32("llama.block_count") orelse 32,
			.n_heads = parser.getU32("llama.attention.head_count") orelse 32,
			.n_kv_heads = parser.getU32("llama.attention.head_count_kv") orelse parser.getU32("llama.attention.head_count") orelse 32,
			.vocab_size = parser.getU32("llama.vocab_size") orelse 32000,
			.seq_len = parser.getU32("llama.context_length") orelse 4096,
			.rope_theta = parser.getF32("llama.rope.freq_base") orelse 10000.0,
			.norm_eps = parser.getF32("llama.attention.layer_norm_rms_epsilon") orelse 1e-5,
		};
	}

	pub fn headDim(self: *const LlamaConfig) usize {
		return self.dim / self.n_heads;
	}
};
