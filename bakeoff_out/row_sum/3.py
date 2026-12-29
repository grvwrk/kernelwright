import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, output_ptr, rows, cols, row_stride, col_stride, block_size: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    x = tl.load(x_ptr + row * row_stride + col * col_stride, mask=col < cols, boundary_check=True)
    tl.store(output_ptr + row * col_stride, tl.sum(x, axis=0))

def solution(x):
    rows, cols = x.shape
    output = torch.zeros(rows, device=x.device, dtype=torch.float32)
    block_size = 32
    num_blocks_row = (rows + block_size - 1) // block_size
    num_blocks_col = (cols + block_size - 1) // block_size
    grid = (num_blocks_row, num_blocks_col)
    block = (block_size, 1)
    ref_kernel[grid, block](x, output, rows, cols, x.stride(0), output.stride(0), block_size)
    return output
