import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def log_softmax_kernel(x_ptr, output_ptr, rows, cols, col_stride, row_stride, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(0)
    col_idx = tl.program_id(1)
    row_start = row_idx * row_stride
    col_start = col_idx * col_stride
    x = tl.load(x_ptr + row_start * cols + col_start, mask=col_idx < cols)
    max_val = -float('inf')
    for i in range(cols):
        max_val = tl.maximum(max_val, tl.load(x_ptr + row_start * cols + i, mask=i < cols))
    exp_x = tl.exp(x - max_val)
    exp_sum = 0.0
    for i in range(cols):
        exp_sum += exp_x
    log_sum = tl.log(exp_sum)
    output = x - max_val - log_sum
    tl.store(output_ptr + row_start * cols + col_start, output, mask=col_idx < cols)

def solution(x):
    rows, cols = x.shape
    x = x.cuda()
    output = torch.zeros_like(x)
    block_size = 32
    grid = (tl.cdiv(rows, block_size), tl.cdiv(cols, block_size))
    threads = (block_size, 1)
    log_softmax_kernel[grid, threads](x, output, rows, cols, cols, rows, block_size)
    return output
