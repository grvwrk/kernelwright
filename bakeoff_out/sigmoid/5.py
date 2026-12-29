import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def sigmoid_kernel(x_ptr, x_shape, y_ptr, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    x_row = row * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x_col = col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = (x_row[:, None] < x_shape[0]) & (x_col[None, :] < x_shape[1])
    x = tl.load(x_ptr + x_row[:, None] * x_shape[1] + x_col[None, :], mask=mask, boundary_check=True)
    y = 1.0 / (1.0 + tl.exp(-x))
    tl.store(y_ptr + x_row[:, None] * x_shape[1] + x_col[None, :], y, mask=mask)

def solution(x):
    rows, cols = x.shape
    y = torch.zeros_like(x)
    BLOCK_SIZE = 32
    num_warps = 4
    num_blocks = (rows + BLOCK_SIZE - 1) // BLOCK_SIZE
    sigmoid_kernel[x.shape[0] // BLOCK_SIZE, x.shape[1] // BLOCK_SIZE](x, x.shape, y, BLOCK_SIZE=BLOCK_SIZE)
    return y
