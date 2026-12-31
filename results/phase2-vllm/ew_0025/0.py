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

    # Step 1: relu(x^2)
    x_sqr = x * x
    x_sqr_relu = tl.where(x_sqr > 0, x_sqr, 0.0)

    # Step 2: relu(x_sqr_relu)
    x_sqr_relu_relu = tl.where(x_sqr_relu > 0, x_sqr_relu, 0.0)

    # Step 3: x * x_sqr_relu_relu
    out = x * x_sqr_relu_relu

    # Store the result
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
