import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, out_ptr, n_rows, n_cols, stride_row, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride_row + cols, mask=mask)
    x_squared = x * x
    x_squared_sum = tl.sum(x_squared, axis=0)
    rsqrt_x_squared_sum = tl.rsqrt(x_squared_sum + 1e-6)
    tl.store(out_ptr + row * stride_row + cols, x * rsqrt_x_squared_sum, mask=mask)

def solution(x):
    x = x.contiguous()
    n_rows, n_cols = x.shape
    out = torch.empty_like(x)
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    grid = (triton.cdiv(n_rows, BLOCK_SIZE),)
    ref_kernel[grid](x, out, n_rows, n_cols, x.stride(0), BLOCK_SIZE=BLOCK_SIZE)
    return out
