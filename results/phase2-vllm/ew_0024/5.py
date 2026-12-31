import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x = -x - y
    x1 = x * x * 0.5
    x2 = x * x * x * x * 0.045
    x3 = x * x * x * x * x * x * x * 0.0005
    x4 = x * x * x * x * x * x * x * x * x * x * 0.00000625
    x = x1 + x2 + x3 + x4
    x = 0.5 * x * (1.0 + tl.erf(x))
    tl.store(out_ptr + offsets, x, mask=mask)

def solution(x, y):
    x, y = x.contiguous(), y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
