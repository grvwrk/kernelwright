import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_sigmoid_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # Gelu function
    gelu_coef = 0.5
    gelu_coeffs = (0.044715, 0.39894118, 0.05244277, 0.31622776)
    x_sq = x * x
    x_cubed = x * x_sq
    x_quartic = x_cubed * x
    gelu = (
        gelu_coef * x
        + gelu_coeffs[0] * x_sq
        + gelu_coeffs[1] * x_cubed
        + gelu_coeffs[2] * x_quartic
    )
    
    # Sigmoid function
    sigmoid = (1.0 / (1.0 + tl.exp(-x)))
    
    # Combine Gelu and Sigmoid
    out = gelu + sigmoid
    
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_sigmoid_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
