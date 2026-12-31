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
    
    # Calculate exp(-x^2)
    exp_neg_x_squared = tl.exp(-x * x)
    
    # Calculate Erf(x)
    erf_x = tl.erf(x)
    
    # Apply the GELU activation function
    gelu_x = exp_neg_x_squared * erf_x + x * (1.0 + erf_x * (2.0 * erf_x - 1.0))
    
    tl.store(out_ptr + offsets, gelu_x, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
