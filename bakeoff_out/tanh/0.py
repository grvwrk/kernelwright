import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def tanh_kernel(
    x_ptr, y_ptr,
    rows, cols,
    BLOCK_SIZE_X: tl.constexpr, BLOCK_SIZE_Y: tl.constexpr
):
    row = tl.program_id(axis=0)
    col = tl.program_id(axis=1)
    x_idx = row * cols + col
    x = tl.load(x_ptr + x_idx)
    
    # Compute tanh using the Taylor series expansion
    # tanh(x) = x - x^3/3 + x^5/15 - x^7/105 + ...
    # For simplicity, we use a small number of terms in the expansion
    term1 = x
    term2 = -x * x * x / 3
    term3 = x * x * x * x * x / 15
    term4 = -x * x * x * x * x * x * x / 105
    y = term1 + term2 + term3 + term4
    
    y_ptr[x_idx] = y

def solution(x):
    rows, cols = x.shape
    BLOCK_SIZE_X = 32
    BLOCK_SIZE_Y = 32
    grid = (triton.cdiv(rows, BLOCK_SIZE_X), triton.cdiv(cols, BLOCK_SIZE_Y))
    y = torch.empty_like(x)
    tanh_kernel[grid, (BLOCK_SIZE_X, BLOCK_SIZE_Y, 1)](x, y, rows, cols)
    return y
