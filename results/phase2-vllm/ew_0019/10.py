import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

# Define the Gelu activation function
def gelu(x):
    return 0.5 * x * (1 + tl.tanh((1 / (0.2 * x + 0.0475)) * x))

# Define the ReLU function
def relu(x):
    return x * (x > 0)

# Define the main kernel
@triton.jit
def ref_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x_relu = relu(-(x))
    x_gelu = gelu(x_relu)
    tl.store(out_ptr + offsets, x_gelu, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
