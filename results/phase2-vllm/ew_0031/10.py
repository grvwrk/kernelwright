import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_shift_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    
    # Implementation of Gelu function
    def gelu(x):
        return 0.5 * x * (1 + torch.tanh(0.7071067811865475 * x))
    
    # Apply Gelu and multiply
    out = gelu(x) * y
    
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_shift_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
