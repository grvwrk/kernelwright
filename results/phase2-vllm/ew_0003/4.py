import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_min_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x_abs = tl.load(x_ptr + offsets, mask=mask, stream=1)
    gelu_x = 0.5 * x + 0.25 * x * (x_abs * (x_abs + 1.0))
    min_value = tl.minimum(x, gelu_x, mask=mask)
    tl.store(out_ptr + offsets, min_value, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_min_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
