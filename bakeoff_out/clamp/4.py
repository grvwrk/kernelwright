import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def clamp_kernel(
    x_ptr,
    x_shape,
    x_stride_rows,
    x_stride_cols,
    output_ptr,
    block_size: tl.constexpr
):
    row = tl.program_id(axis=0)
    col = tl.program_id(axis=1)
    row *= block_size
    col *= block_size
    row = tl.min(row, x_shape[0] - 1)
    col = tl.min(col, x_shape[1] - 1)
    x_val = tl.load(x_ptr + row * x_stride_rows + col * x_stride_cols)
    output_val = tl.clamp(x_val, -1.0, 1.0)
    tl.store(output_ptr + row * x_stride_rows + col * x_stride_cols, output_val)

def solution(x):
    rows = x.shape[0]
    cols = x.shape[1]
    output = torch.empty_like(x)
    block_size = 32
    grid = (triton.cdiv(rows, block_size), triton.cdiv(cols, block_size))
    clamp_kernel[grid](x, x.shape, x.stride(0), x.stride(1), output, block_size=block_size)
    return output
