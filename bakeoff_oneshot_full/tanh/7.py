import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # Compute tanh using the approximation tanh(x) = x / (1 + |x|)
    x_abs = tl.abs(x)
    denom = 1 + x_abs
    tanh_approx = x / denom
    tl.store(out_ptr + offsets, tanh_approx, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    tanh_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
