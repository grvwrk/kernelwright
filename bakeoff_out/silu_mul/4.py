import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def silu_kernel(
    x, y, output,
    rows: tl.constexpr, cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(axis=0)
    col = tl.program_id(axis=1)
    
    x_val = tl.load(x + row * cols + col)
    y_val = tl.load(y + row * cols + col)
    
    silu_val = x_val * (1 + tl.exp(-x_val))
    tl.store(output + row * cols + col, silu_val * y_val)

def solution(x, y):
    rows, cols = x.shape
    output = torch.zeros_like(x)
    num_warps = 4
    block_size = 32
    grid = (triton.cdiv(rows, block_size), triton.cdiv(cols, block_size))
    silu_kernel[grid, block_size, num_warps](x, y, output, rows, cols, block_size)
    return output
