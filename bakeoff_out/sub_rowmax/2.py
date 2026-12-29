import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(
    x_ptr, x_max_ptr, rows, cols, row_stride, max_stride, block_size: tl.constexpr):
    pid = tl.program_id(0)
    row_start = pid * block_size
    row_end = min(row_start + block_size, rows)
    x_row = x_ptr + row_start * row_stride
    max_row = x_max_ptr + row_start * max_stride
    tl.store(max_row, x_row[0])
    for i in range(1, row_end):
        x_val = tl.load(x_row + i * row_stride)
        max_val = tl.load(max_row)
        max_val = tl.max(max_val, x_val)
        tl.store(max_row, max_val)
    tl.store(x_row, x_row - tl.load(max_row))

def solution(x):
    rows, cols = x.shape
    x = x.contiguous()
    x_max = torch.empty_like(x)
    block_size = 32
    grid_size = (rows + block_size - 1) // block_size
    ref_kernel[grid_size, block_size](x, x_max, rows, cols, x.stride(0), x_max.stride(0), block_size)
    return x - x_max
