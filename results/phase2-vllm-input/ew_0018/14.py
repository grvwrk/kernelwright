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
    
    # Compute the square of x
    x_square = x * x
    
    # Compute the constant term
    const_term = 0.5 * x_square + 0.044715 * x_square * x_square
    
    # Compute the exp function of the square term
    exp_term = tl.exp(x_square)
    
    # Compute the tanh function of the square term
    tanh_term = tl.tanh(x_square)
    
    # Compute the final GELU result
    res = const_term * (1.0 + tanh_term) * exp_term
    
    tl.store(out_ptr + offsets, res, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
