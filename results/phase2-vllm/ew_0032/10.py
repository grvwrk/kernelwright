import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_tanh_plus_x_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    # Load the value from the input pointer
    x = tl.load(x_ptr + offsets, mask=mask)

    # Apply tanh
    tanh_x = tl.tanh(x)

    # Apply gelu using the tanh function
    gelu_x = tl.sigmoid(tanh_x) * x + tanh_x

    # Add the original value to the gelu result
    result = gelu_x + x

    # Store the result
    tl.store(out_ptr + offsets, result, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_tanh_plus_x_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
