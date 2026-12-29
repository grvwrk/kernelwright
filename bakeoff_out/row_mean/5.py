import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def mean_kernel(X, Y, rows, cols, row_stride, col_stride, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    base_row = pid * BLOCK_SIZE
    row_mask = base_row < rows
    num_elements = tl.where(row_mask, BLOCK_SIZE, 0).sum()
    start = tl.arange(0, BLOCK_SIZE)
    row = base_row + start
    col = tl.arange(0, BLOCK_SIZE)
    row = row[:, None] + col[None, :]
    row = row * row_stride + col * col_stride
    row = tl.where(row < rows * cols, row, -1)
    row = row * row_mask[:, None]
    x = tl.load(X + row, mask=row_mask[:, None], boundary_check=False)
    y = tl.sum(x, axis=1)
    Y[pid] = y / num_elements

def solution(x):
    rows, cols = x.shape
    row_stride = x.stride(0)
    col_stride = x.stride(1)
    BLOCK_SIZE = 32
    num_blocks = (rows + BLOCK_SIZE - 1) // BLOCK_SIZE
    y = torch.zeros(num_blocks, dtype=torch.float32, device=x.device)
    grid = (num_blocks,)
    mean_kernel[grid](x, y, rows, cols, row_stride, col_stride, BLOCK_SIZE)
    return y.sum() / rows
