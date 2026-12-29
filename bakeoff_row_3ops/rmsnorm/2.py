import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def rsqrt_mean_kernel(x_ptr, out_ptr, n_elements, stride_row, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offsets = row * stride_row + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x_squared = x * x
    mean = tl.sum(x_squared, axis=0, mask=mask) / n_elements
    rsqrt_mean = tl.rsqrt(mean + 1e-6)
    tl.store(out_ptr + row, rsqrt_mean)

def solution(x):
    x = x.contiguous()
    n_rows, n_cols = x.shape
    out = torch.empty(n_rows, device=x.device, dtype=torch.float32)
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    rsqrt_mean_kernel[(n_rows,)](x, out, n_elements=n_rows * n_cols, stride_row=n_cols, BLOCK_SIZE=BLOCK_SIZE)
    return out * x
