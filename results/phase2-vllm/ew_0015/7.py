import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_tanh_abs_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # Compute tanh(x)
    tanh_x = tl.sinh(x) / (tl.cosh(x) + tl.cosh(x))
    
    # Compute abs(tanh(x))
    abs_tanh_x = tl.copysign(tanh_x, x)
    
    # Compute gelu(x) = 0.5 * x * (1 + tanh(abs(x)))
    gelu_x = 0.5 * x * (1.0 + abs_tanh_x)
    
    tl.store(out_ptr + offsets, gelu_x, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_tanh_abs_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
