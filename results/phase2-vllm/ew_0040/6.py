import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_sigmoid_kernel(x_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # Gelu implementation
    gelu_coeff = 0.5
    exp_x = tl.exp(x)
    gelu_term1 = exp_x / (1 + exp_x)
    gelu_term2 = 1 - exp_x / (1 + exp_x)
    gelu = gelu_coeff * (1 + xl0(gelu_term1 * 0.044715, x1=0.05))
    
    # Sigmoid implementation
    sigmoid_param = 1
    sigmoid = 0.5 * (1 + tl.tanh(x / sigmoid_param))
    
    # Combine gelu and sigmoid
    combined = gelu + sigmoid
    
    # Store the result
    tl.store(output_ptr + offsets, combined, mask=mask)

def solution(x):
    x = x.contiguous()
    output = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_sigmoid_kernel[grid](x, output, n, BLOCK_SIZE=1024)
    return output
