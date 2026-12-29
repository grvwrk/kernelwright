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
    # Compute tanh(x) using the Taylor series approximation
    # tanh(x) = x - x^3/3 + x^5/15 - x^7/35 + x^9/1215 - ...
    # We use the first three terms for simplicity
    x_cubed = x * x * x
    x_cubed_div_3 = x_cubed / 3.0
    x_5th = x_cubed * x
    x_5th_div_15 = x_5th / 15.0
    tanh_x = x - x_cubed_div_3 + x_5th_div_15
    tl.store(out_ptr + offsets, tanh_x, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    tanh_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
