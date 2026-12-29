import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def tanh_kernel(x_ptr, y_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    row = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = row[:, None] < n_rows[0] and col < n_cols[0]
    x = tl.load(x_ptr + row[:, None] * n_cols[0] + col, mask=mask)
    y = 2.0 / (1.0 + tl.exp(-2.0 * x)) - 1.0
    tl.store(y_ptr + row[:, None] * n_cols[0] + col, y, mask=mask)

def solution(x):
    rows, cols = x.shape
    x = x.contiguous()
    y = torch.empty_like(x)
    grid = lambda meta: (triton.cdiv(rows, meta['BLOCK_SIZE']), triton.cdiv(cols, meta['BLOCK_SIZE']))
    tanh_kernel[grid, (32, 32, 1)](x, y, rows, cols, BLOCK_SIZE=32)
    return y
