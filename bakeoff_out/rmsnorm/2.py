import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, y_ptr, rows, cols, dtype, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(axis=0)
    col = tl.program_id(axis=1)
    row_block = row * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col_block = col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    
    x = tl.load(x_ptr + row_block * cols + col_block, mask=row_block < rows and col_block < cols, boundary_check=True).to(dtype)
    x_squared = x * x
    sum_x_squared = tl.sum(x_squared)
    mean_x_squared = sum_x_squared / (rows * cols)
    epsilon = 1e-6
    rsqrt = tl.rsqrt(mean_x_squared + epsilon)
    y = x * rsqrt
    
    tl.store(y_ptr + row_block * cols + col_block, y, mask=row_block < rows and col_block < cols, boundary_check=True)

def solution(x):
    rows, cols = x.shape
    dtype = x.dtype
    y = torch.zeros_like(x)
    grid = lambda meta: (triton.cdiv(rows, meta['BLOCK_SIZE']), triton.cdiv(cols, meta['BLOCK_SIZE']))
    ref_kernel[grid, (BLOCK_SIZE, BLOCK_SIZE, 1)](x, y, rows, cols, dtype, BLOCK_SIZE=32)
    return y
