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
    
    # Apply gelu
    gelu_x = x * 0.5 * (1.0 + tl.cosh(3.0 * x / 4.0))
    
    # Apply max
    max_x = tl.maximum(x, gelu_x)
    
    # Apply min
    min_x = tl.minimum(max_x, x)
    
    # Apply tanh
    result = tl.tanh(min_x)
    
    tl.store(out_ptr + offsets, result, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
