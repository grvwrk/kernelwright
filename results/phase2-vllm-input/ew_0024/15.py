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
    # Define the math inside the triton kernel
    temp = -(x + y)  # -(x - y)
    temp = temp * 0.5  # temp * 0.5
    temp = temp * (temp * temp + 1.0)  # temp * (temp * temp + 1.0)
    temp = temp * (temp * temp * 15.0)  # temp * (temp * temp * 15.0)
    # Compute the gelu function
    gelu_output = temp * (1.0 + temp * temp)  # temp * (1.0 + temp * temp)
    tl.store(out_ptr + offsets, gelu_output, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
