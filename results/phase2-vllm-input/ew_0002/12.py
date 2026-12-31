import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offsets, mask=offsets < n_elements)
    abs_x = tl.abs(x)
    gelu_et = tl.erf(abs_x)
    tanh_abs_x = (1 - tl.exp(-2 * abs_x)) / (1 + tl.exp(-2 * abs_x))
    out = tl.tanh(gelu_et) * tanh_abs_x
    tl.store(out_ptr + offsets, out, mask=offsets < n_elements)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    grid = (triton.cdiv(x.numel(), 1024),)
    gelu_tanh_kernel[grid](x, out, x.numel(), BLOCK_SIZE=1024)
    out = torch.tanh(out) * y
    return out
