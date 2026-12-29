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
    
    # Compute the mean squared value
    sum_squared = tl.sum(x * x, axis=0)
    mean_squared = sum_squared / n_elements
    
    # Compute the inverse square root
    inv_sqrt = tl.rsqrt(mean_squared + 1e-6)
    
    # Scale the input tensor
    scaled = x * inv_sqrt
    
    # Store the result
    tl.store(out_ptr + offsets, scaled, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
