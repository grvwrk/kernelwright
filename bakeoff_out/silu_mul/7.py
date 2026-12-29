import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def silu_kernel(x_ptr, y_ptr, output_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    x = tl.load(x_ptr + row * n_cols + col)
    y = tl.load(y_ptr + row * n_cols + col)
    silu_x = x * (1 + tl.exp(-x))
    tl.store(output_ptr + row * n_cols + col, silu_x * y)

def solution(x, y):
    rows, cols = x.shape
    output = torch.empty_like(x)
    grid = (triton.cdiv(rows, BLOCK_SIZE), triton.cdiv(cols, BLOCK_SIZE))
    silu_kernel[grid](x, y, output, rows, cols, BLOCK_SIZE=32)
    return output
