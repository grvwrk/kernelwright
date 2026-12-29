import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(X, Y, rows, cols, row_stride, col_stride, num_warps=4, num_stages=2):
    pid = tl.program_id(0)
    row = pid // cols
    col = pid % cols
    col_start = row * row_stride
    col_end = col_start + cols
    max_x = -float('inf')
    # Find the maximum value in the row
    for col_i in range(col_start, col_end):
        max_x = tl.max(max_x, X[col_i])
    # Subtract the max value and compute the exponential
    exp_x = tl.exp(X[col_start + col] - max_x)
    row_sum = 0.0
    # Sum the exponentials in the row
    for col_i in range(col_start, col_end):
        row_sum += exp_x
    # Compute the softmax
    Y[col_start + col] = exp_x / row_sum

def solution(x):
    rows, cols = x.shape
    row_stride = cols
    x = x.contiguous()
    y = torch.empty_like(x)
    threads = cols
    grid = rows
    softmax_kernel[grid, threads, num_warps=4, num_stages=2](x, y, rows, cols, row_stride, row_stride)
    return y
