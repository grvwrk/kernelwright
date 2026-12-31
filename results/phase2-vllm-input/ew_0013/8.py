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
    # Compute x - -(x) = 2 * x
    x = 2 * x
    # Apply gelu function: gelu(x) = x * (0.5 * (1 + tanh(sqrt(2 / 3) * x)))
    sqrt_2_3 = tl.sqrt(2 / 3)
    tanh_x = tl.tanh(x * sqrt_2_3)
    gelu_x = x * (0.5 * (1 + tanh_x))
    tl.store(out_ptr + offsets, gelu_x, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
