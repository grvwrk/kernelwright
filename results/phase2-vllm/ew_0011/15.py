import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_max_relu_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    max_val = tl.maximum(x, y)
    relu_val = tl.maximum(0.0, max_val)
    gelu_val = 0.5 * relu_val * (1.0 + tl.tanh(0.5 * relu_val + 0.044715 * tl.power(relu_val, 3)))
    tl.store(out_ptr + offsets, gelu_val, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_max_relu_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
