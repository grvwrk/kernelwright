import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def max_reduce_kernel(
    X, X_max, stride_row, stride_col, n_row, n_col, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    grid_size = tl.cdiv(n_row, BLOCK_SIZE)

    r, c = pid % grid_size, pid // grid_size
    X_ptr = X + r * stride_row + c * stride_col

    acc = -torch.inf
    for i in range(BLOCK_SIZE):
        x = tl.load(X_ptr + i * stride_col)
        acc = tl.max(acc, x)
    X_max[r * stride_row + c * stride_col] = acc

@triton.jit
def sub_max_kernel(
    X, X_max, stride_row, stride_col, n_row, n_col, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    grid_size = tl.cdiv(n_row, BLOCK_SIZE)

    r, c = pid % grid_size, pid // grid_size
    X_ptr = X + r * stride_row + c * stride_col
    X_max_ptr = X_max + r * stride_row + c * stride_col

    acc = tl.load(X_max_ptr)
    for i in range(BLOCK_SIZE):
        x = tl.load(X_ptr + i * stride_col)
        tl.store(X_ptr + i * stride_col, x - acc)

@triton.jit
def solution(x):
    stride_row = x.stride(0)
    stride_col = x.stride(1)
    n_row, n_col = x.shape

    X_max = torch.empty_like(x, device='cuda')

    BLOCK_SIZE = 32
    grid_size = tl.cdiv(n_row * n_col, BLOCK_SIZE)

    max_reduce_kernel[grid_size, BLOCK_SIZE](x, X_max, stride_row, stride_col, n_row, n_col, BLOCK_SIZE)
    sub_max_kernel[grid_size, BLOCK_SIZE](x, X_max, stride_row, stride_col, n_row, n_col, BLOCK_SIZE)

    return x
