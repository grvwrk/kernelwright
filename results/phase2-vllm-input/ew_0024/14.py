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
    # Apply first GELU activation
    x1 = x * (0.5 * (1.0 + tl.erf(x * 0.7071067811865475)))
    # Apply second GELU activation
    x2 = x1 * (0.5 * (1.0 + tl.erf(x1 * 0.7071067811865475)))
    tl.store(out_ptr + offsets, x2, mask=mask)

def solution(x, y):
    x, y = x.contiguous(), y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
