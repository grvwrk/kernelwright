import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def rsqrt_mean_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x_squared = x * x
    sum_x_squared = tl.sum(x_squared, axis=0, mask=mask)
    mean_x_squared = sum_x_squared / n_elements
    rsqrt_mean = 1.0 / tl.sqrt(mean_x_squared + 1e-6)
    tl.store(out_ptr + offsets, x * rsqrt_mean, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    rsqrt_mean_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
