import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def clamp_kernel(
    x_ptr, 
    rows, 
    cols, 
    stride_rows_x, 
    stride_cols_x,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    grid_size = tl.cdiv(rows, BLOCK_SIZE)
    row = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col = tl.arange(0, BLOCK_SIZE)
    mask = row < rows
    row = row[mask]
    col = col[mask]
    x = tl.load(x_ptr + row * stride_rows_x + col * stride_cols_x, mask=mask)
    x = tl.where(x < -1.0, -1.0, x)
    x = tl.where(x > 1.0, 1.0, x)
    tl.store(x_ptr + row * stride_rows_x + col * stride_cols_x, x, mask=mask)

def solution(x):
    x = x.contiguous()
    rows, cols = x.shape
    x_ptr = x.data_ptr()
    stride_rows_x = x.stride(0)
    stride_cols_x = x.stride(1)
    grid_size = (tl.cdiv(rows, 32), 1)
    clamp_kernel[grid_size](x_ptr, rows, cols, stride_rows_x, stride_cols_x, 32)
    return x
