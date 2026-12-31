import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

# Define the kernel
@triton.jit
def silu_relu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    relu_sq_x = x ** 2
    silu_x = x * (relu_sq_x + 1.0)
    result = silu_x * x

    tl.store(out_ptr + offsets, result, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    silu_relu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
