import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, out_ptr, n_rows, n_cols, stride_row, stride_col, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offsets = row * stride_row + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_rows * n_cols
    x = tl.load(x_ptr + offsets, mask=mask)
    x_sq = x * x
    row_sum = tl.sum(x_sq, axis=0)
    mean = row_sum / n_cols
    mean += 1e-6
    inv_sqrt_mean = 1 / tl.sqrt(mean)
    tl.store(out_ptr + row * stride_row + offsets, x * inv_sqrt_mean, mask=mask)

def solution(x):
    x = x.contiguous()
    n_rows, n_cols = x.shape
    out = torch.empty_like(x)
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    grid = (triton.cdiv(n_rows, BLOCK_SIZE),)
    ref_kernel[grid](x, out, n_rows, n_cols, x.stride(0), x.stride(1), BLOCK_SIZE=BLOCK_SIZE)
    return out
