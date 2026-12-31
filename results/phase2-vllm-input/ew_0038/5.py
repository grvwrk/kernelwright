import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # Calculate relu^2
    relu_squared = x * x
    
    # Negate relu^2
    neg_relu_squared = -relu_squared
    
    # Minimize with x
    min_val = tl.minimum(neg_relu_squared, x)
    
    # Apply tanh
    tanh_val = tl.tanh(min_val)
    
    # Store the result
    tl.store(out_ptr + offsets, tanh_val, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
