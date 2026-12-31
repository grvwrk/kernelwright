import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # Implement the Gelu function
    gelu_func = lambda x: 0.5 * x * (1 + torch.tanh(0.7071067811865475 * x * x))
    gelu_result = gelu_func(x)
    
    tl.store(out_ptr + offsets, gelu_result, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out

# Example usage
x = torch.randn(1024, 1024)
y = torch.randn(1024, 1024)
result = solution(x, y)
print(result)
