import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def silu_relu2_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    rlu2_x = tl.maximum(x, 0.0)
    rlu2_x_sq = rlu2_x * rlu2_x
    silu_x = (rlu2_x_sq + x) * x
    silu_x = silu_x * (1.0 / (1.0 + silu_x))
    tl.store(out_ptr + offsets, silu_x, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    silu_relu2_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
