import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def tanh_kernel(x, y, ROWS, COLS, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(axis=0)
    col = tl.program_id(axis=1)
    x_row = row * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x_col = col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x_val = tl.load(x + tl.make_2d_index(x_row, x_col))
    y_val = (tl.exp(x_val) - tl.exp(-x_val)) / (tl.exp(x_val) + tl.exp(-x_val))
    tl.store(y + tl.make_2d_index(x_row, x_col), y_val)

def solution(x):
    rows, cols = x.shape
    BLOCK_SIZE = 32
    num_blocks_row = (rows + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_blocks_col = (cols + BLOCK_SIZE - 1) // BLOCK_SIZE
    y = torch.empty_like(x)
    tanh_kernel[grid=(num_blocks_row, num_blocks_col), block=(BLOCK_SIZE, BLOCK_SIZE)](x, y, rows, cols, BLOCK_SIZE)
    return y
