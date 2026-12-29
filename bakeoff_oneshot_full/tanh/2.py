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
    
    # Implement tanh using the series approximation
    # tanh(x) = x - x^3 / 3 + x^5 / 15 - x^7 / 35 + x^9 / 105
    x2 = x * x
    x3 = x2 * x
    x5 = x2 * x3
    x7 = x2 * x5
    x9 = x2 * x7
    tanh_x = x - x3 / 3.0 + x5 / 15.0 - x7 / 35.0 + x9 / 105.0
    
    tl.store(out_ptr + offsets, tanh_x, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    tanh_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
