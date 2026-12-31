import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_silu_tanh_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    silu_x = x * (1.0 / (1.0 + (-x).exp()))
    silu_x = silu_x * (1.0 + (2.0 * (x * silu_x)).exp())
    silu_x = (silu_x / (1.0 + (4.0 / 3.0 * (-x).exp())).exp())
    gelu_x = 0.5 * silu_x * (1.0 + (-silu_x).exp())
    gelu_x = gelu_x * (1.0 + (2.0 / 3.0 * (-silu_x).exp())).exp()
    gelu_x = (gelu_x / (1.0 + (4.0 / 3.0 * (silu_x - 1.0)).exp())).exp()
    tanh_x = tl.tanh(gelu_x)
    tanh_x = tanh_x * (1.0 - (4.0 / 3.0 * (gelu_x - 1.0)).exp())
    tanh_x = tanh_x * (1.0 + (2.0 / 3.0 * (gelu_x + 1.0)).exp())
    tanh_x = (tanh_x / (1.0 + (4.0 / 3.0 * (gelu_x + 1.0)).exp())).exp()
    tl.store(tanh_x + offsets, tanh_x, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_silu_tanh_kernel[grid](x, y, n, BLOCK_SIZE=1024)
    return out
