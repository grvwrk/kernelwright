import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def sum_kernel(
    x, y,
    ROWS: tl.constexpr, COLS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    coords = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x_block = tl.load(x + coords[:, None])
    y_block = x_block.sum(axis=1)
    tl.store(y + pid, y_block)

def solution(x):
    rows, cols = x.shape
    BLOCK_SIZE = 128
    grid_size = (rows + BLOCK_SIZE - 1) // BLOCK_SIZE
    y = torch.empty(rows, dtype=torch.float32, device=x.device)
    sum_kernel[grid_size, BLOCK_SIZE](x, y, rows, cols, BLOCK_SIZE)
    return y
