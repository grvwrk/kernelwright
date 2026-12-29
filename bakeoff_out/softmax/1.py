import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(x_ptr, output_ptr, rows, cols, col_stride, row_stride, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(0)
    col_idx = tl.program_id(1)
    
    x_row = x_ptr + row_idx * row_stride
    output_row = output_ptr + row_idx * row_stride
    
    max_val = -float("inf")
    for j in range(0, cols, BLOCK_SIZE):
        col_val = tl.load(x_row + j * col_stride, mask=j < cols)
        max_val = tl.max(max_val, col_val)
    
    exp_sum = 0.0
    for j in range(0, cols, BLOCK_SIZE):
        col_val = tl.load(x_row + j * col_stride, mask=j < cols)
        exp_val = tl.exp(col_val - max_val)
        exp_sum += exp_val
        tl.store(output_row + j * col_stride, exp_val, mask=j < cols)
    
    for j in range(0, cols, BLOCK_SIZE):
        col_val = tl.load(output_row + j * col_stride, mask=j < cols)
        col_val /= exp_sum
        tl.store(output_row + j * col_stride, col_val, mask=j < cols)

def solution(x):
    rows, cols = x.shape
    output = torch.zeros_like(x)
    
    grid = (triton.cdiv(rows, BLOCK_SIZE), triton.cdiv(cols, BLOCK_SIZE))
    softmax_kernel[grid](x, output, rows, cols, 1, rows, BLOCK_SIZE)
    
    return output
