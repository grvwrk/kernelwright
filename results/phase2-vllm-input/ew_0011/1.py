import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_relu_abs_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    abs_y = tl.abs(y)
    relu_abs_y = tl.maximum(abs_y, 0.0)
    gelu_value = tl.erf(relu_abs_y / 2.0) * (0.5 * (1.0 + tl.erf(relu_abs_y / 2.0)))
    tl.store(out_ptr + offsets, x * gelu_value, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_relu_abs_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
