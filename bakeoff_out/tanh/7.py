import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def tanh_kernel(
    x_ptr, out_ptr, n, c, stride_n, stride_c, BLOCK_SIZE=128
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    x_idx = block_start + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + x_idx * stride_c, mask=x_idx < n)
    y = 2.0 * x / (1.0 + tl.exp(-2.0 * x))
    tl.store(out_ptr + x_idx * stride_c, y, mask=x_idx < n)

def solution(x):
    rows, cols = x.shape
    x = x.contiguous()
    out = torch.empty_like(x)
    grid = lambda meta: (triton.cdiv(rows, meta['BLOCK_SIZE']), 1)
    tanh_kernel[grid](x, out, rows, cols, rows, cols)
    return out
