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
    
    # Implement the Gelu function
    alpha, beta = 0.044715, 0.34857
    exp_x = tl.exp(x)
    sigmoid_x = 1 / (1 + tl.exp(-alpha * x))
    
    gelu_out = 0.5 * x * (1 + exp_x * sigmoid_x)
    
    tl.store(out_ptr + offsets, gelu_out, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
