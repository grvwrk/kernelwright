import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)

    # Calculate min(-(x^2), x)
    x_squared = x * x
    min_x_squared = tl.minimum(-(x_squared + 1e-6), x)  # Add a small epsilon to avoid NaN

    # Calculate tanh(min_x_squared)
    tanh_result = tl.tanh(min_x_squared)

    tl.store(out_ptr + offsets, tanh_result, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
