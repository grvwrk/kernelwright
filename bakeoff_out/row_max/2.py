import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def max_kernel(
    x_ptr, x_shape, x_strides, output_ptr, block_size: tl.constexpr
):
    row_idx = tl.program_id(0)
    col_idx = tl.program_id(1)
    row_offset = row_idx * x_strides[0]
    col_offset = col_idx * x_strides[1]
    x_idx = row_offset + col_offset
    max_val = -float("inf")
    for i in range(block_size):
        idx = x_idx + i * x_strides[1]
        val = tl.load(x_ptr + idx, mask=idx < x_shape[1])
        max_val = tl.max(max_val, val)
    tl.store(output_ptr + col_idx, max_val)

def solution(x):
    rows, cols = x.shape
    block_size = 128
    grid_size = (rows, (cols + block_size - 1) // block_size)
    output = torch.empty(rows, device=x.device, dtype=torch.float32)
    max_kernel[grid_size](x, x.shape, x.stride, output, block_size)
    return output
