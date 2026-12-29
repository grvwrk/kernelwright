import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def relu_square_kernel(x_ptr, y_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col = tl.arange(0, BLOCK_SIZE)
    mask = row < n_rows and col < n_cols
    x = tl.load(x_ptr + row[:, None] * n_cols + col, mask=mask)
    y = tl.relu(x) ** 2
    tl.store(y_ptr + row[:, None] * n_cols + col, y, mask=mask)

def solution(x):
    n_rows, n_cols = x.shape
    y = torch.empty_like(x)
    BLOCK_SIZE = 128
    grid_size = (triton.cdiv(n_rows, BLOCK_SIZE) * triton.cdiv(n_cols, BLOCK_SIZE),)
    relu_square_kernel[grid_size](x, y, n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE)
    return y
