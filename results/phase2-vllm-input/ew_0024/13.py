import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    z = -(x + y)
    z_exp = z * z
    scale = 0.5
    exp2 = 0.044715
    A = scale * (1 + exp2 * (z_exp - 1))
    B = scale * exp2 * (2 * z_exp - 3)
    z_gelu = z * (A + B * z_exp)
    tl.store(out_ptr + offsets, z_gelu, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
