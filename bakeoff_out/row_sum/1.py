import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(
    x_ptr, x_shape, x_strides, output_ptr, block_size: tl.constexpr,
):
    row_id = tl.program_id(0)
    col_id = tl.program_id(1)
    row_offset = row_id * x_strides[0]
    col_offset = col_id * x_strides[1]
    output_offset = row_id * x_strides[0]

    x_val = tl.load(x_ptr + row_offset + col_offset, mask=col_id < x_shape[1])
    tl.store(output_ptr + output_offset, x_val)

def solution(x):
    rows, cols = x.shape
    output = torch.zeros((rows,), dtype=torch.float32, device=x.device)
    block_size = 128
    grid_size = (rows + block_size - 1) // block_size
    ref_kernel[grid_size, grid_size](x, x.shape, x.stride, output, block_size)
    return output
