import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_tanh_abs_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # Calculate |x|
    abs_x = tl.abs(x)
    
    # Calculate tanh(|x|) using Taylor series approximation
    tanh_abs_x = tl.tanh(abs_x)
    
    # Calculate gelu(x) = tanh(abs(x)) * (0.5 + 0.5 * tanh(abs(x))^2)
    gelu_x = tanh_abs_x * (0.5 + 0.5 * tanh_abs_x * tanh_abs_x)
    
    # Store the result
    tl.store(out_ptr + offsets, gelu_x, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_tanh_abs_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
