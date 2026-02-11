const std = @import("std");
const DType = @import("../core/dtype.zig").DType;

pub const QuantizedWeight = struct {
	data: []const u8,
	dtype: DType,
	n_rows: usize,
	n_cols: usize,

	pub fn numElements(self: QuantizedWeight) usize {
		return self.n_rows * self.n_cols;
	}

	pub fn blockSize(self: QuantizedWeight) usize {
		return self.dtype.blockSize();
	}

	pub fn bytesPerBlock(self: QuantizedWeight) usize {
		return self.dtype.bytesPerBlock();
	}

	pub fn byteSize(self: QuantizedWeight) usize {
		const elements = self.numElements();
		const block_sz = self.blockSize();
		const bytes_per_blk = self.bytesPerBlock();
		const num_blocks = (elements + block_sz - 1) / block_sz;
		return num_blocks * bytes_per_blk;
	}

	pub fn getRowBlocks(self: QuantizedWeight, row: usize) []const u8 {
		const block_sz = self.blockSize();
		const bytes_per_blk = self.bytesPerBlock();
		const blocks_per_row = (self.n_cols + block_sz - 1) / block_sz;
		const row_bytes = blocks_per_row * bytes_per_blk;
		const start = row * row_bytes;
		return self.data[start .. start + row_bytes];
	}
};
