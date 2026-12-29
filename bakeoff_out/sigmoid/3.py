import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def sigmoid_kernel(
    x_ptr, 
    output_ptr,
    n_rows, 
    n_cols,
    BLOCK_SIZE: tl.constexpr
):
    row = tl.program_id(axis=0)
    col = tl.program_id(axis=1)
    row_offset = row * n_cols
    col_offset = col * BLOCK_SIZE
    num_elements = min(BLOCK_SIZE, n_cols - col_offset)
    
    x_values = tl.load(x_ptr + row_offset + col_offset, mask=num_elements > 0)
    output_values = 1 / (1 + tl.exp(-x_values))
    
    tl.store(output_ptr + row_offset + col_offset, output_values, mask=num_elements > 0)

def solution(x):
    x = x.contiguous()
    output = torch.empty_like(x)
    grid = lambda meta: (
        triton.cdiv(x.shape[0], meta['BLOCK_SIZE']),
        triton.cdiv(x.shape[1], meta['BLOCK_SIZE']),
    )
    sigmoid_kernel[grid](x, output, x.shape[0], x.shape[1], BLOCK_SIZE=32)
    return output
