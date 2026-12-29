import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def mean_kernel(x_ptr, output_ptr, rows, cols, row_stride, col_stride, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(axis=0)
    col = tl.program_id(axis=1)
    
    if row >= rows:
        return
    
    start_col = col * BLOCK_SIZE
    end_col = min(start_col + BLOCK_SIZE, cols)
    sum_val = 0.0
    for c in range(start_col, end_col):
        sum_val += tl.load(x_ptr + row * row_stride + c * col_stride)
    
    # Reduce across the block
    sum_val = tl.block_reduce(sum_val, BLOCK_SIZE)
    
    if col == 0:
        tl.store(output_ptr + row * row_stride, sum_val / BLOCK_SIZE)

def solution(x):
    rows, cols = x.shape
    output = torch.zeros(rows, dtype=torch.float32, device=x.device)
    
    grid = lambda meta: (tl.cdiv(rows, meta['BLOCK_SIZE']), 1)
    mean_kernel[grid](x, output, rows, cols, x.stride(0), x.stride(1), BLOCK_SIZE=32)
    
    return output
