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
    
    # Compute GELU
    gelu = 0.5 * x * (1 + tl.tanh(0.79788416 * x + 0.044715 * x * x))
    
    # Compute sigmoid
    sigmoid = 1 / (1 + tl.exp(-x))
    
    # Combine results
    out = gelu + sigmoid
    
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_sigmoid_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
