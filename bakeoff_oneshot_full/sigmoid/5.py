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
    # Sigmoid computation using Taylor series approximation
    term = x
    sum = term
    term = term * term * 0.5
    sum = sum + term
    term = term * x * -0.16666666666666666
    sum = sum + term
    term = term * x * 0.041666666666666664
    sum = sum + term
    term = term * x * -0.008333333333333333
    sum = sum + term
    term = term * x * 0.001388888888888889
    sum = sum + term
    tl.store(out_ptr + offsets, 1.0 / (1.0 + tl.exp(-sum)), mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    sigmoid_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
