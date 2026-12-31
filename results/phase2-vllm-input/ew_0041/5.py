import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    
    # Sigmoid
    val = 0.5 * (1.0 + tl.tanh(x + 0.044715 * (x * x)))
    
    # Gelu
    val = val * (1.0 + 0.044715 * (x * x) * val * val)
    
    # Silu
    val = val * (1.0 / (1.0 + tl.exp(-x)))
    
    # Tanh
    val = tl.tanh(val - y)
    
    tl.store(out_ptr + offsets, val, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 512),)
    gelu_kernel[grid](x, y, out, n, BLOCK_SIZE=512)
    return out
