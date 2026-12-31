import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

# Define the Gelu and Sigmoid functions
@triton.jit
def gelu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    gelu = 0.5 * x * (1.0 + tl.erf(x / 1.4142135623730951))
    tl.store(out_ptr + offsets, gelu, mask=mask)

@triton.jit
def sigmoid_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    sigmoid = 0.5 * (1.0 + tl.tanh(x * 0.5))
    tl.store(out_ptr + offsets, sigmoid, mask=mask)

@triton.jit
def ref_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    gelu = gelu_kernel[grid](x_ptr, out_ptr, n_elements, BLOCK_SIZE)
    sigmoid = sigmoid_kernel[grid](x_ptr, out_ptr, n_elements, BLOCK_SIZE)
    ref = tl.load(x_ptr + offsets, mask=mask)
    ref = gelu + sigmoid
    tl.store(out_ptr + offsets, ref, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
