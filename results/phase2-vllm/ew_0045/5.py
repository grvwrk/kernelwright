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
    silu = tl.sigmoid(y_ptr[offset + tl.arange(0, 1024)])
    relu = tl.relu(x_ptr[offset + tl.arange(0, 1024)] * silu)
    tl.store(out_ptr + offset + tl.arange(0, 1024), relu)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    N = x.numel()
    grid = (triton.cdiv(N, 1024),)
    ref_kernel[grid](x, y, out, N=N)
    return out
