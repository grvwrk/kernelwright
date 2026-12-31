import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # Approximate the GELU function using its Taylor series expansion
    # x * (1 + 0.25 * x^2) is an approximation, which works for small values
    x_approx = x * (1.0 + 0.25 * x * x)
    x_approx[tl.where(x < 0)] = -0.5 * x[tl.where(x < 0)] * (1 + (1 - x[tl.where(x < 0)]) ** 0.5)
    tl.store(out_ptr + offsets, x_approx, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
