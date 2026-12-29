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
    block_id = pid * BLOCK_SIZE
    row = block_id
    col = tl.arange(0, BLOCK_SIZE)[:, None]
    
    if row < rows and col < cols:
        x_val = tl.load(x_ptr + row * cols + col)
        y_val = tl.load(y_ptr + row * cols + col)
        tl.store(output_ptr + row * cols + col, x_val + y_val)

def solution(x, y):
    rows, cols = x.shape
    output = torch.empty_like(x)
    grid = lambda meta: (triton.cdiv(rows, meta['BLOCK_SIZE']), 1)
    add_kernel[grid](x, y, output, rows, cols, BLOCK_SIZE=128)
    return output
