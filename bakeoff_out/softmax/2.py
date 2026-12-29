import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(
    X, Y, N, C, RowId, ColId, CACHE_LINE_SIZE=32
):
    # Shared memory for the softmax intermediate
    x = tl.tensor(0.0, dtype=tl.float32)
    y = tl.tensor(0.0, dtype=tl.float32)

    # Each block will handle one row
    row = tl.program_id(0)

    # Compute the maximum value in the row
    row_start = row * C
    max_val = tl.max(X[row_start:row_start + C])

    # Compute the exponential values
    exp_x = tl.exp(X[row_start:row_start + C] - max_val)

    # Compute the sum of the exponential values
    sum_exp = tl.sum(exp_x)

    # Compute the softmax values
    y = exp_x / sum_exp

    # Write the result to the output tensor
    Y[row_start:row_start + C] = y

@triton.jit
def softmax_kernel_fused(
    X, Y, N, C, RowId, ColId, CACHE_LINE_SIZE=32
):
    # Shared memory for the softmax intermediate
    x = tl.tensor(0.0, dtype=tl.float32)
    y = tl.tensor(0.0, dtype=tl.float32)

    # Each block will handle one row
    row = tl.program_id(0)

    # Compute the maximum value in the row
    row_start = row * C
    max_val = tl.max(X[row_start:row_start + C])

    # Compute the exponential values
    exp_x = tl.exp(X[row_start:row_start + C] - max_val)

    # Compute the sum of the exponential values
    sum_exp = tl.sum(exp_x)

    # Compute the softmax values
    y = exp_x / sum_exp

    # Write the result to the output tensor
    Y[row_start:row_start + C] = y

def solution(x):
    rows, cols = x.shape
    X = x.to(torch.float32).cuda()
    Y = torch.zeros_like(x).cuda()

    # Create a grid of blocks
    grid = lambda meta: (rows, 1)

    # Create a block of threads
    block = lambda meta: (cols, 1, 1)

    # Launch the kernel
    softmax_kernel[grid, block](X, Y, rows, cols, None, None)

    return Y
