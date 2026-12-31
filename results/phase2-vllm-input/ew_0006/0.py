import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def sigmoid_ref_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    relu_y = tl.max(y, 0.0)
    silu_y = relu_y / (1.0 + tl.exp(-relu_y))
    sigmoid_y = 1.0 / (1.0 + tl.exp(-silu_y))
    sigmoid_x = 1.0 / (1.0 + tl.exp(-x))
    out = sigmoid_x * sigmoid_y
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    sigmoid_ref_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
