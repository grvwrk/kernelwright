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
    x_minus_x = x - -(x)
    y = tl.load(x_minus_x, mask=mask)
    y_sqr = y * y
    z = tl.load(x_minus_x, mask=mask)
    z_sqr = z * z
    tanh_2 = 2.0 / (1.0 + z_sqr)
    gelu_out = y * tanh_2 + y_sqr * (1.0 - tanh_2)
    tl.store(out_ptr + offsets, gelu_out, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
