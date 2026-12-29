import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def log_softmax_kernel(x_ptr, out_ptr, n_elements, rows, cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // cols
    col = pid % cols
    offsets = row * cols + col
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    
    max_x = tl.max(x, axis=-1, mask=mask)
    exp_x = tl.exp(x - max_x[None])
    sum_exp_x = tl.sum(exp_x, axis=-1, mask=mask)
    log_sum_exp_x = tl.log(sum_exp_x)
    out = x - max_x[None] - log_sum_exp_x
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    rows, cols = x.shape
    grid = (triton.cdiv(n, 1024),)
    log_softmax_kernel[grid](x, out, n, rows, cols, BLOCK_SIZE=1024)
    return out
