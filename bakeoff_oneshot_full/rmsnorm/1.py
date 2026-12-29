import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def rsqrt_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x_squared = x * x
    mean = tl.reduce(x_squared, tl.sum, axis=0, mask=mask) / n_elements
    mean += 1e-6
    rsqrt_mean = tl.rsqrt(mean)
    tl.store(out_ptr + offsets, x * rsqrt_mean, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    rsqrt_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
