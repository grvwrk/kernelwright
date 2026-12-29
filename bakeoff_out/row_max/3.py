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
    row = tl.program_id(0)
    col = tl.program_id(1)
    row_offset = row * x_strides[0]
    col_offset = col * x_strides[1]
    x_idx = row_offset + col_offset
    row_end = row_offset + x_shape[1]
    max_val = x_ptr[x_idx]
    for i in range(row_offset + 1, row_end):
        val = x_ptr[i]
        max_val = tl.max(max_val, val)
    output_ptr[0] = max_val

def solution(x):
    x = x.contiguous()
    x_shape = x.shape
    x_strides = x.stride()
    output = torch.zeros((x_shape[0],), dtype=torch.float32, device=x.device)
    grid = (triton.cdiv(x_shape[0], 32), 1)
    block = (32, 1, 1)
    max_kernel[grid, block](x_ptr=x.data_ptr(), x_shape=x_shape, x_strides=x_strides, output_ptr=output.data_ptr())
    return output
