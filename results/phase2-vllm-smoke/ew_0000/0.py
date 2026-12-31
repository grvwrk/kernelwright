import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def tanh_ref_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # Implement the minimum function using max and min
    min_val = tl.min(x, torch.nn.functional.gelu(x))[0]
    max_val = tl.max(x, torch.nn.functional.gelu(x))[0]
    
    # Implement the maximum function using max and min
    x = tl.max(min_val, max_val)
    
    # Use triton's tanh function
    result = tl.tanh(x)
    
    tl.store(out_ptr + offsets, result, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    tanh_ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
