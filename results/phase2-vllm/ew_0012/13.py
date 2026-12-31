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
    x_abs = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    out = tl.maximum(x_abs, y)
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x, y):
    x_abs = torch.abs(x)
    x_abs = x_abs.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x_abs)
    n = x_abs.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x_abs, y, out, n, BLOCK_SIZE=1024)
    return out
