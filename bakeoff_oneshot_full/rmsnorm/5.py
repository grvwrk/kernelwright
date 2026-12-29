import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def rsqrt_and_scale_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    sum_of_squares = tl.sum(x * x, axis=0)
    mean = sum_of_squares / n_elements
    inv_sqrt_mean = tl.rsqrt(mean + 1e-6)
    tl.store(out_ptr + offsets, x * inv_sqrt_mean, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    rsqrt_and_scale_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
