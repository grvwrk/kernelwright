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
    
    # Compute relu(x) and square it
    relu_x = tl.maximum(x, 0.0)
    relu_x_squared = relu_x * relu_x
    
    # Compute minimum(-(relu_x_squared), x)
    min_value = tl.minimum(relu_x_squared, x)
    
    # Compute tanh(min_value)
    tanh_min_value = tl.tanh(min_value)
    
    # Save result
    mask = offsets < n_elements
    tl.store(out_ptr + offsets, tanh_min_value, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
