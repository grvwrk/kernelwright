import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def silu_kernel(
    x_ptr, y_ptr, output_ptr,
    rows, cols, ROWS_PER_BLOCK, COLS_PER_BLOCK
):
    pid = tl.program_id(axis=0)
    grid = tl.program_range(axis=0)
    row = pid * ROWS_PER_BLOCK + tl.arange(ROWS_PER_BLOCK)
    col = pid * COLS_PER_BLOCK + tl.arange(COLS_PER_BLOCK)
    row = row[:, None]
    col = col[None, :]
    mask = (row < rows) & (col < cols)
    x = tl.load(x_ptr + row * cols + col, mask=mask)
    y = tl.load(y_ptr + row * cols + col, mask=mask)
    silu = x * (1.0 / (1.0 + tl.exp(-x)))
    output = silu * y
    tl.store(output_ptr + row * cols + col, output, mask=mask)

def solution(x, y):
    rows, cols = x.shape
    ROWS_PER_BLOCK = 32
    COLS_PER_BLOCK = 32
    num_blocks = (rows + ROWS_PER_BLOCK - 1) // ROWS_PER_BLOCK, (cols + COLS_PER_BLOCK - 1) // COLS_PER_BLOCK
    output = torch.zeros_like(x)
    silu_kernel[(*num_blocks,)](x, y, output, rows, cols, ROWS_PER_BLOCK, COLS_PER_BLOCK)
    return output
