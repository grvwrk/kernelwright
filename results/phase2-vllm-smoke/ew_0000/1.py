import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    
    x_min = tl.minimum(x, torch.nn.functional.gelu(x))
    x_max = tl.maximum(x, torch.nn.functional.gelu(x))
    
    x_tanh = tl.tanh(x_min)
    
    tl.store(out_ptr + offsets, x_tanh, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    grid = (triton.cdiv(x.numel(), 1024),)
    ref_kernel[grid](x, out, x.numel(), BLOCK_SIZE=1024)
    return out
