import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def tanh_kernel(
    x_ptr, y_ptr,
    n_rows, n_cols,
    BLOCK_SIZE: tl.constexpr
):
    row = tl.program_id(axis=0)
    col = tl.program_id(axis=1)
    x = tl.load(x_ptr + row * n_cols + col)
    y = tl.math.tanh(x)
    tl.store(y_ptr + row * n_cols + col, y)

def solution(x):
    rows, cols = x.shape
    x = x.cuda()
    y = torch.empty_like(x)
    threads_per_block = 32
    blocks_per_grid_x = (cols + threads_per_block - 1) // threads_per_block
    blocks_per_grid_y = (rows + threads_per_block - 1) // threads_per_block
    tanh_kernel[blocks_per_grid_y, blocks_per_grid_x, threads_per_block](x, y, rows, cols)
    return y
