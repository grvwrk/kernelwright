import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # Compute absolute value
    abs_x = x
    
    # Compute Gelu
    gelu = tl.celu(abs_x)
    
    # Apply tanh
    tanh_gelu = tl.tanh(gelu)
    
    # Scale by y
    y_ptr = out_ptr + offsets
    y = tl.load(y_ptr, mask=mask)
    result = tanh_gelu * y
    
    tl.store(out_ptr + offsets, result, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_tanh_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
