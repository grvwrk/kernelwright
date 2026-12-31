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
    
    # Compute gelu(x) manually
    y = x * 0.5
    y_3 = y / 3.0
    y_7 = y_3 / 7.0
    y_11 = y_7 / 11.0
    
    exp_y = tl.exp(y)
    tanh_x = tl.tanh(x)
    
    # Approximate erf(x) using the Taylor series
    erf_approx = y_3 * exp_y - y_7 * exp_y * tanh_x + y_11 * exp_y * tanh_x * (1 - tanh_x * tanh_x)
    
    # Use the approximation to compute gelu(x)
    gelu_x = erf_approx * x + (1 - erf_approx) * x * x
    
    tl.store(out_ptr + offsets, gelu_x, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
