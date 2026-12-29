import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // (BLOCK_SIZE // 32)
    col = pid % (BLOCK_SIZE // 32)
    offsets = row * n_cols + col
    mask = offsets < n_rows * n_cols
    x = tl.load(x_ptr + offsets, mask=mask)
    sum_squared = tl.sum(x * x, axis=1, keepdims=True)
    mean = sum_squared / n_cols
    rsqrt_mean = tl.rsqrt(mean + 1e-6)
    tl.store(out_ptr + offsets, x * rsqrt_mean, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n_rows, n_cols = x.shape
    grid = (triton.cdiv(n_rows * n_cols, 32),)
    ref_kernel[grid](x, out, n_rows, n_cols, BLOCK_SIZE=32)
    return out
