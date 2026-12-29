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
    
    # Find the maximum value to stabilize log_softmax
    max_val = tl.max(x, axis=0, mask=mask)
    x -= max_val
    
    # Compute the exponential of x
    exp_x = tl.exp(x)
    
    # Compute the sum of the exponentials
    exp_sum = tl.sum(exp_x, axis=0, mask=mask)
    
    # Compute the log_softmax
    log_softmax = x - tl.log(exp_sum)
    
    tl.store(out_ptr + offsets, log_softmax, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    log_softmax_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
