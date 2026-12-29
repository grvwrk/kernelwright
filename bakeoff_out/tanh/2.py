import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def tanh_kernel(
    x_ptr, 
    y_ptr,
    rows: tl.constexpr, 
    cols: tl.constexpr, 
    BLOCK_SIZE: tl.constexpr
):
    row = tl.program_id(axis=0)
    col = tl.program_id(axis=1)
    x_idx = row * cols + col
    x = tl.load(x_ptr + x_idx)
    y = tl.tanh(x)
    y_idx = row * cols + col
    tl.store(y_ptr + y_idx, y)

def solution(x):
    rows, cols = x.shape
    x = x.contiguous()
    y = torch.empty_like(x)
    grid = (triton.cdiv(rows, 32), triton.cdiv(cols, 32))
    block = (32, 32, 1)
    tanh_kernel[grid, block](x, y, rows, cols, 32)
    return y
