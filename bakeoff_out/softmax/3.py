import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(
    X, Y, 
    rows: tl.constexpr, cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    row = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col = tl.arange(0, cols)

    Xa = X[row[:, None], col]
    max_val = tl.max(Xa, axis=1)
    Xa = Xa - max_val[:, None]

    exp_Xa = tl.exp(Xa)
    sum_exp_Xa = tl.sum(exp_Xa, axis=1)
    Y[row[:, None], col] = exp_Xa / sum_exp_Xa[:, None]

@triton.jit
def logsumexp_kernel(
    X, Y, 
    rows: tl.constexpr, cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    row = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col = tl.arange(0, cols)

    Xa = X[row[:, None], col]
    max_val = tl.max(Xa, axis=1)
    Xa = Xa - max_val[:, None]

    exp_Xa = tl.exp(Xa)
    sum_exp_Xa = tl.sum(exp_Xa, axis=1)
    Y[row] = max_val + tl.log(sum_exp_Xa)

@triton.jit
def softmax_logsumexp_kernel(
    X, Y, 
    rows: tl.constexpr, cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    row = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col = tl.arange(0, cols)

    Xa = X[row[:, None], col]
    max_val = tl.max(Xa, axis=1)
    Xa = Xa - max_val[:, None]

    exp_Xa = tl.exp(Xa)
    sum_exp_Xa = tl.sum(exp_Xa, axis=1)
    Y[row[:, None], col] = exp_Xa / sum_exp_Xa[:, None]
    Y[row] = max_val + tl.log(sum_exp_Xa)

def solution(x):
    x = x.contiguous()
    rows, cols = x.shape
    BLOCK_SIZE = 32
    grid = (triton.cdiv(rows, BLOCK_SIZE), 1)
    Y = torch.zeros_like(x)
    softmax_kernel[grid, BLOCK_SIZE](x, Y, rows, cols, BLOCK_SIZE)
    return Y
