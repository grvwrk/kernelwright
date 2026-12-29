import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def rsqrt_mean_kernel(x_ptr, out_ptr, n_elements, stride_row, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_elements
    x_row = tl.load(x_ptr + row * stride_row + cols, mask=mask)
    x_squared = x_row * x_row
    mean = tl.sum(x_squared, axis=0) / n_elements
    rsqrt_mean = tl.rsqrt(mean + 1e-6)
    tl.store(out_ptr + row, rsqrt_mean)

def solution(x):
    x = x.contiguous()
    n_rows, n_cols = x.shape
    out = torch.empty(n_rows, device=x.device, dtype=x.dtype)
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    rsqrt_mean_kernel[(n_rows,)](x, out, n_cols, x.stride(0), BLOCK_SIZE=BLOCK_SIZE)
    return x * out
