import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def leaky_relu_kernel(
    x_ptr, 
    y_ptr, 
    rows, 
    cols, 
    stride_rows_x, 
    stride_cols_x, 
    stride_rows_y, 
    stride_cols_y,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    x_coord = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    y_coord = tl.arange(0, BLOCK_SIZE)
    x_idx = x_coord[:, None] * stride_cols_x + y_coord[None, :] * stride_rows_x
    x_idx = x_idx.to(tl.int32)
    y_idx = x_coord[:, None] * stride_cols_y + y_coord[None, :] * stride_rows_y
    y_idx = y_idx.to(tl.int32)

    x = tl.load(x_ptr + x_idx, mask=(x_idx < rows * cols), eviction_policy="none")
    y = tl.where(x > 0, x, 0.01 * x)
    tl.store(y_ptr + y_idx, y, mask=(y_idx < rows * cols))

def solution(x):
    rows, cols = x.shape
    x_ptr = x.data_ptr()
    output = torch.empty_like(x)
    y_ptr = output.data_ptr()
    BLOCK_SIZE = 32
    grid = lambda meta: (triton.cdiv(rows, meta['BLOCK_SIZE']), triton.cdiv(cols, meta['BLOCK_SIZE']))
    leaky_relu_kernel[grid](x_ptr, y_ptr, rows, cols, 1, 1, 1, 1, BLOCK_SIZE)
    return output
