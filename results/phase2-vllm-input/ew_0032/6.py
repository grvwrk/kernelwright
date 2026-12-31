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
    
    # Tanh function
    tanh_mask = mask & (x < 1.7157287525381059e+00)
    tanh_val = tl.load(x_ptr + offsets, mask=tanh_mask)
    tanh_val = tl.where(tanh_val < 0.0, 0.0, tanh_val * (1.0 + 2.0 / (tl.exp(tanh_val) + tl.exp(-tanh_val))))
    
    # Gelu function
    gelu_mask = mask & (x >= 1.7157287525381059e+00)
    gelu_val = tl.load(x_ptr + offsets, mask=gelu_mask)
    gelu_val = np.sqrt(0.5) * (tanh_val + 1.0)
    
    # Combine results
    out_val = tl.where(mask & tanh_mask, tanh_val, gelu_val)
    
    tl.store(out_ptr + offsets, out_val, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_tanh_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
