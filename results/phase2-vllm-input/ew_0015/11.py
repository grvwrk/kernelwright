import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_tanh_abs_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    abs_x = tl.where(x < 0, -x, x)  # abs(x)
    tanh_abs_x = tl.tanh(abs_x)  # tanh(abs(x))
    gelu_value = tl.mul(tanh_abs_x, 0.5 * (1 + tl.erf(abs_x / 1.414)))  # 0.5 * (1 + erf(abs(x) / 1.414))
    tl.store(out_ptr + offsets, gelu_value, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_tanh_abs_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
