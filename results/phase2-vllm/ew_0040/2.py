import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_sigmoid_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # Define GELU and Sigmoid functions here
    # GELU: x * 0.5 * (1 + tanh(sqrt(2/π) * x))
    # Sigmoid: 1 / (1 + exp(-x))
    def gelu(x):
        sqrt2pi = 0.7071067811865475
        return x * 0.5 * (1 + tl.tanh(sqrt2pi * x))
    
    def sigmoid(x):
        return 1 / (1 + tl.exp(-x))
    
    # Compute GELU and Sigmoid
    gelu_x = gelu(x)
    sigmoid_x = sigmoid(x)
    
    # Store the result
    tl.store(out_ptr + offsets, gelu_x + sigmoid_x, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_sigmoid_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
