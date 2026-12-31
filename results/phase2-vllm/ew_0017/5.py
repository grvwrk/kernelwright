import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, y_ptr, out_ptr, N: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * tl.cdiv(N, 1024)
    mask = offset < N
    x = tl.load(x_ptr + offset, mask=mask)
    y = tl.load(y_ptr + offset, mask=mask)
    out = tl.maximum(tl.abs(x) - tl.nn.functional.gelu(y), 0.0)
    tl.store(out_ptr + offset, out, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    grid = (triton.cdiv(x.numel(), 1024),)
    ref_kernel[grid](x, y, out, N=x.numel())
    return out
