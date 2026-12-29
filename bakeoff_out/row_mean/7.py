import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def mean_kernel(x_ptr, output_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    x = tl.load(x_ptr + tl.program_id(0) * n_cols + tl.program_id(1))
    col_sum = tl.sum(x, axis=0)
    col_mean = col_sum / n_rows
    tl.store(output_ptr + tl.program_id(1), col_mean)

def solution(x):
    rows, cols = x.shape
    output = torch.zeros(cols, dtype=torch.float32, device=x.device)
    grid = (rows * cols + BLOCK_SIZE - 1) // BLOCK_SIZE
    mean_kernel[grid, cols](x, output, rows, cols, BLOCK_SIZE=BLOCK_SIZE)
    return output
