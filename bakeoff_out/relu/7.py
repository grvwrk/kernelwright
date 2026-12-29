import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def relu_kernel(
    x_ptr, y_ptr,
    rows, cols,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start_row = pid * BLOCK_SIZE
    grid_rows = tl.cdiv(rows, BLOCK_SIZE)
    if block_start_row >= grid_rows:
        return
    row = block_start_row + tl.arange(0, BLOCK_SIZE)
    col = tl.arange(0, BLOCK_SIZE)
    idx = row[:, None] * cols + col
    x = tl.load(x_ptr + idx, mask=idx < rows * cols)
    y = tl.maximum(x, 0)
    tl.store(y_ptr + idx, y, mask=idx < rows * cols)

def solution(x):
    rows, cols = x.shape
    x_ptr = x.data_ptr()
    y = torch.empty_like(x)
    y_ptr = y.data_ptr()
    BLOCK_SIZE = 128
    grid_size = (tl.cdiv(rows, BLOCK_SIZE), 1)
    relu_kernel[grid_size, BLOCK_SIZE](x_ptr, y_ptr, rows, cols, BLOCK_SIZE=BLOCK_SIZE)
    return y
