import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def relu_kernel(
    x_ptr, 
    output_ptr, 
    n_rows, 
    n_cols, 
    BLOCK_SIZE: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    row_offset = row * n_cols
    col_offset = col * BLOCK_SIZE
    x_val = tl.load(x_ptr + row_offset + col_offset)
    output_val = tl.max(x_val, 0.0)
    tl.store(output_ptr + row_offset + col_offset, output_val)

def solution(x):
    x = x.contiguous()
    output = torch.empty_like(x)
    grid = (triton.cdiv(x.shape[0], 32), triton.cdiv(x.shape[1], 32))
    relu_kernel[grid](x, output, x.shape[0], x.shape[1], 32)
    return output
