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
    # Implement gelu function: gelu(x) = x * tanh(1.7159 * x) / 2 + 0.5
    gelu_x = x * tl.tanh(1.7159 * x) / 2.0 + 0.5
    tl.store(out_ptr + offsets, gelu_x, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return torch.mul(out, y)
