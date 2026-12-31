import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def tanh_min_relu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    
    x_squared = x * x
    relu_x_squared = tl.maximum(x_squared, 0.0)
    
    min_value = tl.minimum(-relu_x_squared, x)
    tanh_min_value = tl.tanh(min_value)
    
    tl.store(out_ptr + offsets, tanh_min_value, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    tanh_min_relu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
