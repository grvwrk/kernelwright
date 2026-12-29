import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, output_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    x = tl.load(x_ptr + row * n_cols + col, mask=col < n_cols)
    x2 = x * x
    row_sum = tl.sum(x2, axis=0)
    row_sum = tl.math.rsqrt(row_sum + 1e-6)
    tl.store(output_ptr + row * n_cols + col, x * row_sum, mask=col < n_cols)

def solution(x):
    n_rows, n_cols = x.shape
    output = torch.zeros_like(x)
    block_size = 32
    grid = (triton.cdiv(n_rows, block_size), triton.cdiv(n_cols, block_size))
    ref_kernel[grid, block_size](x, output, n_rows, n_cols, block_size)
    return output
