import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def sigmoid_kernel(
    x_ptr,  # pointer to input tensor
    y_ptr,  # pointer to output tensor
    rows,  # number of rows
    cols,  # number of columns
    BLOCK_SIZE: tl.constexpr,  # block size
):
    row = tl.program_id(axis=0)
    col = tl.program_id(axis=1)
    x = tl.load(x_ptr + row * cols + col, mask=row < rows and col < cols)
    y = 1 / (1 + tl.exp(-x))
    tl.store(y_ptr + row * cols + col, y, mask=row < rows and col < cols)

def solution(x):
    rows, cols = x.shape
    BLOCK_SIZE = 32
    grid = (triton.cdiv(rows, BLOCK_SIZE), triton.cdiv(cols, BLOCK_SIZE))
    y = torch.zeros_like(x)
    sigmoid_kernel[grid, BLOCK_SIZE](x, y, rows, cols)
    return y
