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
    x_neg = -x
    exp_x = tl.exp(x_neg)
    exp_2x = exp_x + exp_x
    p = (-x_neg + exp_2x) / (exp_2x + 1.0e-10)
    out = p * tl.sqrt(exp_2x - p * p)
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x, y):
    x, y = x.contiguous(), y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
