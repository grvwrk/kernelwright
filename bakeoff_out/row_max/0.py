import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def max_kernel(x_ptr, output_ptr, rows, cols, row_stride, col_stride, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(axis=0)
    col = tl.program_id(axis=1)
    
    x = tl.load(x_ptr + row * row_stride + col * col_stride)
    max_val = x
    for i in range(1, cols):
        x = tl.load(x_ptr + row * row_stride + (col + i) * col_stride)
        max_val = tl.maximum(max_val, x)
    tl.store(output_ptr + row * row_stride + col * col_stride, max_val)

def solution(x):
    rows, cols = x.shape
    row_stride = cols
    col_stride = 1
    output = torch.empty(rows, device=x.device, dtype=torch.float32)
    grid = lambda meta: (triton.cdiv(rows, meta['BLOCK_SIZE']), 1)
    max_kernel[grid, (BLOCK_SIZE, 1)](x, output, rows, cols, row_stride, col_stride, BLOCK_SIZE=32)
    return output
