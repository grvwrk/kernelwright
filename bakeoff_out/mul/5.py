import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def triton_mul_kernel(
    x_ptr, y_ptr, output_ptr,
    rows: tl.constexpr, cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    
    if row >= rows or col >= cols:
        return
    
    x_idx = row * cols + col
    y_idx = row * cols + col
    
    x_val = tl.load(x_ptr + x_idx)
    y_val = tl.load(y_ptr + y_idx)
    
    output_val = x_val * y_val
    
    tl.store(output_ptr + x_idx, output_val)

def solution(x, y):
    rows, cols = x.shape
    BLOCK_SIZE = 32
    
    output = torch.zeros_like(x)
    
    grid = (triton.cdiv(rows, BLOCK_SIZE), triton.cdiv(cols, BLOCK_SIZE))
    triton_mul_kernel[grid](x, y, output, rows, cols, BLOCK_SIZE)
    
    return output
