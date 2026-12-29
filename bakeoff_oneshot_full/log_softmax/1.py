import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def log_softmax_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # Find the maximum value for numerical stability
    max_val = tl.max(x, mask=mask)
    x = x - max_val
    
    # Compute the exponential and sum
    exp_x = tl.exp(x, mask=mask)
    sum_exp = tl.sum(exp_x, mask=mask)
    
    # Compute the log softmax
    out = x - tl.log(sum_exp, mask=mask)
    
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    log_softmax_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
