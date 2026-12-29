import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(x_ptr, y_ptr, rows, cols, block_size: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    
    x = tl.load(x_ptr + row * cols + col)
    max_val = -float('inf')
    with tl.no_sync():
        for i in range(cols):
            max_val = tl.max(max_val, x_ptr[row * cols + i])
    
    exp_sum = 0.0
    with tl.no_sync():
        for i in range(cols):
            exp_val = tl.exp(x_ptr[row * cols + i] - max_val)
            exp_sum += exp_val
    
    for i in range(cols):
        y_ptr[row * cols + i] = tl.exp(x_ptr[row * cols + i] - max_val) / exp_sum

def solution(x):
    x = x.contiguous()
    y = torch.empty_like(x)
    rows, cols = x.shape
    grid = (rows + 31) // 32, (cols + 31) // 32
    softmax_kernel[grid, (32, 32)](x, y, rows, cols)
    return y
