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
    
    # tanh(x)
    tanh_x = 2 * (x * (0.5 * (1 + torch.exp(-2 * (x * (1 + torch.exp(x))))))) - 1
    
    # gelu_tanh(x) = tanh(x) * (1 + 0.5 * (1 - tanh(x)^2))
    gelu_tanh = tanh_x * (1 + 0.5 * (1 - tanh_x * tanh_x))
    
    # return (gelu_tanh + x)
    result = gelu_tanh + x
    
    tl.store(out_ptr + offsets, result, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 512),)
    gelu_tanh_kernel[grid](x, out, n, BLOCK_SIZE=512)
    return out
