import torch
import triton
import triton.language as tl

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
def gelu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # x - -(x) = 2 * x
    x_minus_neg_x = x * 2.0
    # Apply GELU function: GELU(x) = 0.5 * x * (1 + tanh(x))
    gelu_value = x_minus_neg_x * (0.5 + F.tanh(0.5 * x_minus_neg_x))
    tl.store(out_ptr + offsets, gelu_value, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
