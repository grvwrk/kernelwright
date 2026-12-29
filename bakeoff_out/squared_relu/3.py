import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def relu_squared_kernel(x_ptr, y_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    row = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_row = row < n_rows
    mask_col = col < n_cols
    mask = mask_row[:, None] & mask_col
    x = tl.load(x_ptr + row[:, None] * n_cols + col, mask=mask)
    y = tl.maximum(x, 0) ** 2
    tl.store(y_ptr + row[:, None] * n_cols + col, y, mask=mask)

def solution(x):
    n_rows, n_cols = x.shape
    output = torch.zeros_like(x)
    BLOCK_SIZE = 32
    num_blocks = (n_rows + BLOCK_SIZE - 1) // BLOCK_SIZE * (n_cols + BLOCK_SIZE - 1) // BLOCK_SIZE
    relu_squared_kernel[None, num_blocks](x, output, n_rows, n_cols, BLOCK_SIZE)
    return output
