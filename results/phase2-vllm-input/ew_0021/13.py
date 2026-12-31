import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def relu_silu_square_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # SILU activation
    silu_x = tl.silu(x)
    
    # ReLU
    relu_x = tl.where(x < 0, 0, silu_x)
    
    # Square
    square_x = relu_x * relu_x
    
    tl.store(out_ptr + offsets, square_x, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    relu_silu_square_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
