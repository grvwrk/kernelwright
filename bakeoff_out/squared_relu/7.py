import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def relu_square_kernel(
    x_ptr,  # pointer to the input tensor
    y_ptr,  # pointer to the output tensor
    rows,   # number of rows in the tensor
    cols,   # number of columns in the tensor
    BLOCK_SIZE: tl.constexpr,  # block size
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    x_idx = row * cols + col
    y_idx = row * cols + col

    x = tl.load(x_ptr + x_idx)
    y = tl.relu(x) ** 2

    tl.store(y_ptr + y_idx, y)

def solution(x):
    rows, cols = x.shape
    BLOCK_SIZE = 32
    grid = ((rows + BLOCK_SIZE - 1) // BLOCK_SIZE, (cols + BLOCK_SIZE - 1) // BLOCK_SIZE)
    y = torch.zeros_like(x)
    relu_square_kernel[grid, BLOCK_SIZE](x, y, rows, cols)
    return y
