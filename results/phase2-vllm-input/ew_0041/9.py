import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    silu = 1.0 / (1.0 + tl.exp(-x))
    silu_sub_y = silu - y
    gelu = 0.5 * (1.0 + tl.erf(silu_sub_y / math.sqrt(2)))
    tanh = 1.0 / (1.0 + tl.exp(-2.0 * gelu))
    tl.store(out_ptr + offsets, tanh, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
