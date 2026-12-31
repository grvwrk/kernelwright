import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    gelu = tl.copysign(0.5 * x, x) * (1.0 + 0.045*x**3 * (1.0 + 0.005*x**2))
    max_ = tl.maximum(x, gelu)
    min_ = tl.minimum(x, x)
    t = max_(min_, x)
    tl.store(out_ptr + offsets, tl.tanh(t), mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
