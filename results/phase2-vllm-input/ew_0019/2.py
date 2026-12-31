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
    
    # Calculate -x
    neg_x = -x
    
    # Apply ReLU
    relu = tl.maximum(neg_x, 0)
    
    # Apply Gelu
    gelu_part = 0.5 * relu * (1.0 + tl.tanh(0.7071067811865475 * relu))
    sig_part = 0.5 * tl.tanh(relu)
    out = gelu_part + sig_part * relu
    
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
