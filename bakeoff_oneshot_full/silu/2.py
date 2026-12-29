import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def sigmoid_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x_exp = -x
    x_exp_clipped = tl.where(x_exp > -8, x_exp, -8)
    x_exp_sum = tl.math.exp(x_exp_clipped)
    x_exp_sum_inv = 1.0 / (1.0 + x_exp_sum)
    tl.store(out_ptr + offsets, x * x_exp_sum_inv, mask=mask)

@triton.jit
def ref_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    sig = tl.load(out_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x * sig, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    sigmoid_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
