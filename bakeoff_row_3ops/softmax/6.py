import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(x_ptr, out_ptr, n_elements, stride, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # Compute the maximum value for numerical stability
    max_x = tl.max(x, axis=0)
    x -= max_x
    
    # Compute the exponentials
    exp_x = tl.exp(x, mask=mask)
    
    # Compute the sum of the exponentials
    sum_exp_x = tl.sum(exp_x, axis=0)
    
    # Compute the softmax
    out = exp_x / sum_exp_x
    
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x):
    x = x.contiguous()
    n_elements = x.numel()
    out = torch.empty_like(x)
    grid = (triton.cdiv(n_elements, 1024),)
    softmax_kernel[grid](x, out, n_elements, x.stride(0), BLOCK_SIZE=1024)
    return out
