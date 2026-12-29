import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_kernel(x_ptr, y_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    row_start = pid * BLOCK_SIZE
    col_start = pid * BLOCK_SIZE
    num_rows = n_rows - row_start
    num_cols = n_cols - col_start
    row_start = row_start * n_cols
    x = tl.load(x_ptr + row_start + col_start * n_cols, mask=num_rows * num_cols > 0, boundary_check=[0, 0])
    # Using the approximation for the CDF of the standard normal distribution
    y = 0.5 * (1 + tl.exp(-1.702 * tl.sqrt(1 - tl.pow(x, 2)) * (0.044715 * tl.pow(x, 3) + 0.5383 * x + 0.731025)))
    tl.store(y_ptr + row_start + col_start * n_cols, y, mask=num_rows * num_cols > 0, boundary_check=[0, 0])

def solution(x):
    rows, cols = x.shape
    BLOCK_SIZE = 128
    grid = ((rows + BLOCK_SIZE - 1) // BLOCK_SIZE, (cols + BLOCK_SIZE - 1) // BLOCK_SIZE)
    y = torch.empty_like(x)
    gelu_kernel[grid, BLOCK_SIZE](x, y, rows, cols)
    return y
