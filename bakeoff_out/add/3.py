import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(
    x_ptr, y_ptr, output_ptr,
    rows, cols, 
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    num_blocks = tl.cdiv(rows, BLOCK_SIZE)

    i = pid
    j = tl.arange(0, cols)
    x_idx = i * cols + j
    y_idx = i * cols + j
    output_idx = i * cols + j

    x = tl.load(x_ptr + x_idx)
    y = tl.load(y_ptr + y_idx)
    output = x + y

    tl.store(output_ptr + output_idx, output)

def solution(x, y):
    rows, cols = x.shape
    output = torch.zeros_like(x)
    
    num_warps = 4
    BLOCK_SIZE = 32
    grid = (triton.cdiv(rows, BLOCK_SIZE), 1)
    block = (BLOCK_SIZE, 1)
    
    add_kernel[grid, block, num_warps](x, y, output, rows, cols, BLOCK_SIZE)
    
    return output
