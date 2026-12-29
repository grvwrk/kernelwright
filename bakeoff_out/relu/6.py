import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def relu_kernel(
    x_ptr, y_ptr,
    n_rows, n_cols,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    grid_size = tl.cdiv(n_rows * n_cols, BLOCK_SIZE)
    row = pid // n_cols
    col = pid % n_cols
    x_idx = row * n_cols + col
    x = tl.load(x_ptr + x_idx)
    y = tl.relu(x)
    tl.store(y_ptr + x_idx, y)

def solution(x):
    rows, cols = x.shape
    BLOCK_SIZE = 128
    grid_size = tl.cdiv(rows * cols, BLOCK_SIZE)
    y = torch.empty_like(x)
    relu_kernel[grid_size, BLOCK_SIZE](x, y, rows, cols)
    return y
