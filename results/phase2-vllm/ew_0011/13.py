import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_max_relay_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    abs_y = tl.abs(y)
    max_x = tl.maximum(x, abs_y)
    x_plus_abs_y = max_x + abs_y
    # Compute tanh value
    tanh_value = x_plus_abs_y * (1 - x_plus_abs_y) * 0.5 + 0.5
    # Compute gelu value
    gelu_value = tanh_value * max_x
    tl.store(out_ptr + offsets, gelu_value, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_max_relay_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
