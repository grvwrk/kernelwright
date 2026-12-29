import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(axis=0)
    col = tl.program_id(axis=1)
    x = tl.load(x_ptr + row * cols + col)
    y = tl.load(y_ptr + row * cols + col)
    tl.store(output_ptr + row * cols + col, x + y)

def solution(x, y):
    rows, cols = x.shape
    output = torch.empty_like(x)
    grid = (triton.cdiv(rows, BLOCK_SIZE), triton.cdiv(cols, BLOCK_SIZE))
    add_kernel[grid, (BLOCK_SIZE, BLOCK_SIZE)](x, y, output, rows, cols, BLOCK_SIZE=32)
    return output
