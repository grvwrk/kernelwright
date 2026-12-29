import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def mean_kernel(
    x, 
    output, 
    rows, 
    cols, 
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    grid_size = tl.cdiv(rows, BLOCK_SIZE)
    row = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col = tl.arange(0, cols)
    mask = row < rows
    x = tl.load(x + row[:, None] * cols + col, mask=mask, boundary_check=False)
    col_sum = tl.sum(x, axis=1)
    row_count = tl.full((BLOCK_SIZE,), BLOCK_SIZE, dtype=tl.float32)
    row_sum = tl.reduce(col_sum, tl.arange(BLOCK_SIZE), tl.sum, neutral=0.0, boundary_check=False)
    tl.store(output + pid, row_sum / row_count)

def solution(x):
    rows, cols = x.shape
    output = torch.zeros(rows, dtype=torch.float32, device=x.device)
    threads_per_block = 32
    blocks_per_grid = (rows + threads_per_block - 1) // threads_per_block
    mean_kernel[blocks_per_grid, threads_per_block](x, output, rows, cols, BLOCK_SIZE=threads_per_block)
    return output
