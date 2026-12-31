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
    
    abs_x = tl.load(x_ptr + offsets, mask=mask)
    neg_abs_x = -abs_x
    
    tanh_val = tl.tanh(neg_abs_x)
    gelu_val = 0.5 * tl.erfc(neg_abs_x / 1.414) + 0.5
    
    res = gelu_val * tanh_val
    res = res * 2.0 - 1.0
    
    tl.store(out_ptr + offsets, res, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
