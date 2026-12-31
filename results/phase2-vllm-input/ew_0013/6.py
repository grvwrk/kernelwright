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
    x_minus_neg_x = x - -(x)
    exp_x2_plus_1 = (2 * x + 1) * (2 * x + 1) + 1
    exp_x2_plus_1 = exp_x2_plus_1 ** 0.5
    gelu = (x_minus_neg_x * exp_x2_plus_1) / (1 + exp_x2_plus_1)
    tl.store(out_ptr + offsets, gelu, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
