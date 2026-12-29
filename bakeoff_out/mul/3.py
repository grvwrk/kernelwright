import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(
    x_ptr, y_ptr, output_ptr,
    rows, cols, 
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    row_start = block_start // cols
    col_start = block_start % cols

    x_row = row_start + tl.arange(0, BLOCK_SIZE)[:, None]
    x_col = col_start + tl.arange(0, BLOCK_SIZE)[None, :]
    y_col = col_start + tl.arange(0, BLOCK_SIZE)[None, :]
    
    x = tl.load(x_ptr + x_row * cols + x_col, mask=(x_row < rows) & (x_col < cols))
    y = tl.load(y_ptr + x_row * cols + y_col, mask=(x_row < rows) & (y_col < cols))
    
    output = x * y
    
    tl.store(output_ptr + x_row * cols + x_col, output, mask=(x_row < rows) & (x_col < cols))

def solution(x, y):
    rows, cols = x.shape
    output = torch.zeros_like(x)
    grid = lambda meta: (triton.cdiv(rows * cols, meta['BLOCK_SIZE']),)
    ref_kernel[grid](x, y, output, rows, cols, BLOCK_SIZE=128)
    return output
