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

    # Implement the gelu function using the given formula
    # gelu(x) = x * (0.5 * (1 + tanh(0.75 * x + 0.125)))
    x_scaled = x * 0.75
    tanh_result = tl.tanh(x_scaled + 0.125)
    gelu_result = x * (0.5 * (1 + tanh_result))

    tl.store(out_ptr + offsets, gelu_result, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
