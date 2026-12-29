import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(
    x_ptr, y_ptr,
    rows, cols, stride_x, stride_y,
    BLOCK_SIZE: tl.constexpr, ROWS: tl.constexpr
):
    pid = tl.program_id(axis=0)
    row = pid * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + row[:, None] * stride_x + col[None, :])
    x2 = x * x
    x2_mean = tl.sum(x2) / cols
    y = x * tl.rsqrt(x2_mean + 1e-6)
    tl.store(y_ptr + row[:, None] * stride_y + col[None, :], y)

def solution(x):
    rows, cols = x.shape
    x = x.contiguous()
    y = torch.empty_like(x)
    grid = lambda meta: (triton.cdiv(rows, meta['ROWS']), 1)
    ref_kernel[grid, (BLOCK_SIZE, 1)](x, y, rows, cols, x.stride(0), y.stride(0), BLOCK_SIZE=BLOCK_SIZE, ROWS=ROWS)
    return y
