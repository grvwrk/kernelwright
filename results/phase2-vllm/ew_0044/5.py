import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, y_ptr, out_ptr, N: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * tl.cdiv(N, 1024) + tl.arange(0, 1024)
    x = tl.load(x_ptr + offsets)
    y = tl.load(y_ptr + offsets)
    relu_y = tl.maximum(0.0, y)
    relu_y = tl.maximum(0.0, relu_y)
    out = (x * relu_y) ** 2
    tl.store(out_ptr + offsets, out)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    N = x.numel()
    grid = (triton.cdiv(N, 1024),)
    ref_kernel[grid](x, y, out, N=N)
    return out
