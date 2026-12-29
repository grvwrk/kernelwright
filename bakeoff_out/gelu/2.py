import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_kernel(x_ptr, y_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col = tl.arange(0, BLOCK_SIZE)
    mask = row[:, None] < rows[None, :] & col < cols[:, None]
    x = tl.load(x_ptr + row[:, None] * cols + col)
    x = x * (1.0 + 0.5 * x * (1.702 + 0.676 * x * (1.266 + 0.374 * x * (1.128 + 0.354 * x * 0.288)))))
    y = x * tl.exp(-x * x * 0.5)
    y = 0.5 * (1.0 + y)
    tl.store(y_ptr + row[:, None] * cols + col, y, mask=mask)

def solution(x):
    rows, cols = x.shape
    output = torch.zeros_like(x)
    grid = lambda meta: (triton.cdiv(rows, meta['BLOCK_SIZE']), triton.cdiv(cols, meta['BLOCK_SIZE']))
    gelu_kernel[grid, (32, 32)](x, output, rows, cols, BLOCK_SIZE=32)
    return output
