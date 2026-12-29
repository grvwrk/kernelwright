import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, out_ptr, n_rows, n_cols, stride_row, stride_col, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_rows * n_cols
    x = tl.load(x_ptr + offsets * stride_col, mask=mask)
    x_squared = x * x
    sum_x_squared = tl.sum(x_squared, axis=0)
    mean_x_squared = sum_x_squared / n_cols
    rsqrt_mean_x_squared = tl.rsqrt(mean_x_squared + 1e-6)
    out = x * rsqrt_mean_x_squared
    tl.store(out_ptr + offsets * stride_col, out, mask=mask)

def solution(x):
    x = x.contiguous()
    n_rows, n_cols = x.shape
    out = torch.empty_like(x)
    BLOCK_SIZE = triton.next_power_of_2(n_rows * n_cols)
    ref_kernel[(triton.cdiv(n_rows * n_cols, BLOCK_SIZE),)](x, out, n_rows, n_cols, x.stride(0), x.stride(1), BLOCK_SIZE=BLOCK_SIZE)
    return out
