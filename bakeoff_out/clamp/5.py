import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def clamp_kernel(x_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    row_start = pid * BLOCK_SIZE
    col_start = 0
    x = tl.load(x_ptr + row_start * cols + col_start)
    x = tl.clamp(x, -1.0, 1.0)
    tl.store(x_ptr + row_start * cols + col_start, x)

def solution(x):
    rows, cols = x.shape
    BLOCK_SIZE = 32
    grid = lambda meta: (triton.cdiv(rows, BLOCK_SIZE), 1)
    clamp_kernel[grid, (BLOCK_SIZE,)](x, rows, cols, BLOCK_SIZE)
    return x
