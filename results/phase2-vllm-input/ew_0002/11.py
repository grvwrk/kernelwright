import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

# Define the kernel
@triton.jit
def ref_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    # Compute tanh and gelu
    tanh_val = tl.tanh(tl.nn.functional.gelu(tl.abs(x)))
    gelu_val = tanh_val * y
    tl.store(out_ptr + offsets, gelu_val, mask=mask)

def solution(x, y):
    # Ensure inputs are contiguous
    x = x.contiguous()
    y = y.contiguous()
    # Create an output tensor of the same shape as x
    out = torch.empty_like(x)
    # Compute the number of elements
    n = x.numel()
    # Define the grid for the kernel
    grid = (triton.cdiv(n, 1024),)
    # Launch the kernel
    ref_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
