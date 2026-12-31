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
    
    # Compute x - -(x) = 2x
    two_x = x * 2.0
    
    # Compute the square of x using Taylor's expansion around 0
    x_squared = x * x
    
    # Compute the cube of x using Taylor's expansion around 0
    x_cubed = x * x_squared
    
    # Compute the fourth power of x using Taylor's expansion around 0
    x_quadrupled = x * x_cubed
    
    # Use the Taylor series expansion for the Gaussian error function
    # erf(x) = (2/sqrt(pi)) * integral from 0 to x of exp(-t^2) dt
    # Using the approximation erf(x) ~ 2x / (sqrt(pi) * (1 + 0.5 * x^2 + 0.0416666667 * x^4))
    erf_approx = two_x / (tl.sqrt(tl.constexpr(pi)) * (1 + 0.5 * x_squared + 0.0416666667 * x_quadrupled))
    
    # Apply the Gaussian error function approximation
    out = erf_approx * (1 + 0.5 * x_squared + 0.0416666667 * x_quadrupled)
    
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
