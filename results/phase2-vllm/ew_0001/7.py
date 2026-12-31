import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, y_ptr, out_ptr, n_elements, GROUP_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    group_id = pid // GROUP_SIZE
    offsets = group_id * GROUP_SIZE * 2 + tl.arange(0, GROUP_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    silu_value = 1.0 / (1.0 + tl.exp(-x))
    silu_value = tl.where(silu_value == float('inf'), tl.ones_like(silu_value), silu_value)
    out = -silu_value * y
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, y, out, n, GROUP_SIZE=1024)
    return out
