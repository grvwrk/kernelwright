import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_silu_tanh_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    
    silu_val = 1.0 / (1.0 + tl.exp(-x))
    silu_slope = x * (1.0 - silu_val)
    silu = x * (silu_val + silu_slope)
    
    silu_c = silu + 0.044715 * silu.pow(3)
    silu_tanh = 6.0 * silu_c.pow(2) / (6.0 - silu_c.pow(3))
    
    out = silu_tanh
    
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_silu_tanh_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
