import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, out_ptr, n_rows, n_cols,:block_size_x=32, block_size_y=32):
    row = tl.program_id(axis=0)
    col = tl.program_id(axis=1)
    x = tl.load(x_ptr + row * n_cols + col)
    sigmoid_x = 1.0 / (1.0 + tl.exp(-x))
    out = x * sigmoid_x
    tl.store(out_ptr + row * n_cols + col, out)

def solution(x):
    n_rows, n_cols = x.shape
    x = x.contiguous()
    out = torch.zeros_like(x)
    threads_per_block = (32, 32)
    blocks_per_grid_x = (n_cols + threads_per_block[0] - 1) // threads_per_block[0]
    blocks_per_grid_y = (n_rows + threads_per_block[1] - 1) // threads_per_block[1]
    ref_kernel[blocks_per_grid_x, blocks_per_grid_y, threads_per_block](x, out, n_rows, n_cols)
    return out
