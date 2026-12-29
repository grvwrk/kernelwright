import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def sigmoid_kernel(
    x_ptr, y_ptr, rows, cols, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    block_row_start = pid * BLOCK_SIZE
    grid_rows = rows // BLOCK_SIZE

    # Compute the row indices for the current block
    row_indices = block_row_start + tl.arange(0, BLOCK_SIZE)
    col_indices = tl.arange(0, cols)

    # Load the values from x
    x_val = tl.load(x_ptr + row_indices[:, None] * cols + col_indices[None, :])

    # Compute the sigmoid
    e_x = tl.exp(x_val)
    denom = e_x + 1.0
    y_val = e_x / denom

    # Store the result in y
    tl.store(y_ptr + row_indices[:, None] * cols + col_indices[None, :], y_val)

def solution(x):
    # Get the shape of the input tensor
    rows, cols = x.shape

    # Allocate output tensor
    y = torch.zeros_like(x)

    # Configure the grid and block size
    BLOCK_SIZE = 32
    grid = (rows + BLOCK_SIZE - 1) // BLOCK_SIZE, cols
    block = (BLOCK_SIZE, 1)

    # Launch the kernel
    sigmoid_kernel[grid, block](x, y, rows, cols, BLOCK_SIZE=BLOCK_SIZE)

    return y
