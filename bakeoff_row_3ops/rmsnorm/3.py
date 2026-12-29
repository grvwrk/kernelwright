import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, out_ptr, n_rows, n_cols, stride_row, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols
    x = tl.load(x_ptr + row * stride_row + offsets, mask=mask)
    x_norm = tl.sum(x * x, axis=0)
    x_norm_inv = tl.rsqrt(x_norm + 1e-6)
    tl.store(out_ptr + row * stride_row + offsets, x * x_norm_inv, mask=mask)

def solution(x):
    x = x.contiguous()
    n_rows, n_cols = x.shape
    out = torch.empty_like(x)
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    ref_kernel[(n_rows,)](x, out, n_rows, n_cols, x.stride(0), BLOCK_SIZE=BLOCK_SIZE)
    return out
