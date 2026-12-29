import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_kernel(x_ptr, y_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col = tl.arange(0, BLOCK_SIZE)
    mask = row[:, None] < n_rows[pid]
    x = tl.load(x_ptr + row[:, None] * n_cols + col, mask=mask)
    g = 0.5 * (1.0 + tl.exp(-1.702 * tl.abs(x)))
    y = x * g
    tl.store(y_ptr + row[:, None] * n_cols + col, y, mask=mask)

def solution(x):
    n_rows = x.shape[0]
    n_cols = x.shape[1]
    grid = (triton.cdiv(n_rows, 32),)
    y = torch.empty_like(x)
    gelu_kernel[grid](x, y, n_rows, n_cols, 32)
    return y
