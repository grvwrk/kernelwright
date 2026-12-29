import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def tanh_kernel(
    X,          # input
    X2,         # output
    n_row,      #! scalar
    n_col,      #! scalar
    stride0,    #! scalar
    stride1,    #! scalar
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    grid_size = tl.cdiv(n_row * n_col, BLOCK_SIZE)
    row = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col = tl.arange(0, BLOCK_SIZE)
    mask = row[:, None] < n_row[0] and col[None, :] < n_col[0]
    X2 = tl.tensor(X2, dtype=tl.float32)
    X = tl.tensor(X, dtype=tl.float32)
    r = X[row, col]
    e_r = 1 + tl.exp(-r)
    e_neg_r = 1 + tl.exp(r)
    X2[row, col] = (e_r - e_neg_r) / (e_r + e_neg_r)
    X2 = tl.tensor(X2, dtype=tl.float32)
    X2 = X2.to(X)
    tl.store(X2 + pid * stride0, X2, mask=mask)

def solution(X):
    X2 = torch.empty_like(X)
    n_row, n_col = X.shape
    stride0, stride1 = X.stride()
    BLOCK_SIZE = 1024
    grid_size = (n_row * n_col + BLOCK_SIZE - 1) // BLOCK_SIZE
    tanh_kernel[grid_size, BLOCK_SIZE](X, X2, n_row, n_col, stride0, stride1)
    return X2
