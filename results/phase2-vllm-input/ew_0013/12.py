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
    # Compute the first part of the gelu function: x - 0
    x_minus_zero = x - 0
    # Compute the second part of the gelu function: (x - 0) * x
    x_minus_zero_times_x = x_minus_zero * x
    # Apply the gelu function result
    gelu_result = tl.select(x_minus_zero_times_x >= 0, x_minus_zero_times_x * 0.5 * (1.0 + x_minus_zero_times_x ** 0.5), x_minus_zero_times_x * 0.5 * (1.0 - x_minus_zero_times_x ** 0.5))
    # Store the result
    tl.store(out_ptr + offsets, gelu_result, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
