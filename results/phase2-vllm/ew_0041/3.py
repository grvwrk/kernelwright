import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def tanh_gelu_silu_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    silu_x = 1.0 / (1.0 + tl.exp(-x))
    silu_x_minus_y = silu_x - y
    gelu_x = (1.0 + 0.044715 * tl.square(silu_x_minus_y)) * tl.erfc(-1.0 * silu_x_minus_y / 3.0861625472674055)
    out = tl.tanh(gelu_x)
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    tanh_gelu_silu_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
