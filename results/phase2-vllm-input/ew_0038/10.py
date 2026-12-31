import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

# Define the Triton kernel
@triton.jit
def ref_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # Compute x**2
    x_squared = x * x
    
    # Compute -(x**2) and x
    min_val = -x_squared
    current_val = x
    
    # Compute minimum
    final_val = tl.where(min_val < current_val, min_val, current_val)
    
    # Compute tanh(final_val)
    tanh_val = tl.tanh(final_val)
    
    # Store the result
    tl.store(out_ptr + offsets, tanh_val, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
