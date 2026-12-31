import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_relay_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # Apply relu
    relux = tl.maximum(-x, 0)
    
    # Apply gelu
    r_exps = 0.5 * relux + 0.045 * tl.exp(2.0 * relux - 1.0)
    gelux = relux * r_exps
    
    tl.store(out_ptr + offsets, gelux, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_relay_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
