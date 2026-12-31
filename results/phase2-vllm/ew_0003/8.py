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
    
    # Compute the absolute value of x
    abs_x = tl.abs(x)
    
    # Compute the Gelu function
    gelu = 0.5 * x * (1 + tl.tanh(0.79788416 * abs_x))
    
    # Compute the minimum of x and the Gelu function
    min_value = tl.minimum(x, gelu)
    
    tl.store(out_ptr + offsets, min_value, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
