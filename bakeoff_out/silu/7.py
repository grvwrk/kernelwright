import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(
    x_ptr, y_ptr,
    rows, cols,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start_row = pid * BLOCK_SIZE
    block_start_col = pid * BLOCK_SIZE
    row_range = block_start_row + tl.arange(0, BLOCK_SIZE)
    col_range = block_start_col + tl.arange(0, BLOCK_SIZE)
    m = row_range[:, None] < rows
    n = col_range[None, :] < cols
    row, col = tl.meshgrid(m, n)
    idx = row * cols + col
    x = tl.load(x_ptr + idx, mask=m * n)
    s = 1 / (1 + tl.exp(-x))
    y = x * s
    tl.store(y_ptr + idx, y, mask=m * n)

def solution(x):
    rows, cols = x.shape
    x = x.contiguous()
    y = torch.empty_like(x)
    threads_per_block = 32
    blocks_per_grid = ((rows + threads_per_block - 1) // threads_per_block) * ((cols + threads_per_block - 1) // threads_per_block)
    ref_kernel[blocks_per_grid, threads_per_block](x.data_ptr(), y.data_ptr(), rows, cols)
    return y
