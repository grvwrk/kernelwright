import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def sigmoid_kernel(
    x_ptr, output_ptr,
    rows, cols, 
    BLOCK_SIZE_X: tl.constexpr, BLOCK_SIZE_Y: tl.constexpr
):
    row = tl.program_id(axis=0)
    col = tl.program_id(axis=1)
    x = x_ptr[row * cols + col]
    sigmoid = 1 / (1 + tl.exp(-x))
    output_ptr[row * cols + col] = x * sigmoid

def solution(x):
    rows, cols = x.shape
    BLOCK_SIZE_X = 32
    BLOCK_SIZE_Y = 32
    grid = ((rows + BLOCK_SIZE_Y - 1) // BLOCK_SIZE_Y, (cols + BLOCK_SIZE_X - 1) // BLOCK_SIZE_X)
    output = torch.zeros_like(x, device=x.device)
    sigmoid_kernel[grid, (BLOCK_SIZE_Y, BLOCK_SIZE_X)](x, output, rows, cols)
    return output
