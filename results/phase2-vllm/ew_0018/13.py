import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_kernel(x_ptr, out_ptr, N: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * tl.MAX_BLOCK_SIZE + tl.arange(0, tl.MAX_BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(x_ptr + offsets, mask=mask)
    exp_x = tl.exp(x)
    gelu_input = (1 + tl.erf(x / 3.0)) / 2.0
    gelu_output = exp_x / (1 + exp_x) * gelu_input
    tl.store(out_ptr + offsets, gelu_output, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, tl.MAX_BLOCK_SIZE),)
    gelu_kernel[grid](x, out, N=n)
    return out
