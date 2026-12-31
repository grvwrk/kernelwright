import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_and_sigmoid_kernel(x_ptr, y_ptr, z_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # Compute gelu(x)
    gelu_x = 0.5 * x * (1 + tl.tanh(tl.sqrt(2 / 3.144719) * x + x * x))
    
    # Compute sigmoid(x)
    sigmoid_x = 0.5 * (1 + tl.tanh(0.5 * x))
    
    # Combine the results
    y = gelu_x + sigmoid_x
    
    # Write the result back to the output tensor
    tl.store(y_ptr + offsets, y, mask=mask)
    tl.store(z_ptr + offsets, sigmoid_x, mask=mask)

def solution(x):
    x = x.contiguous()
    y = torch.empty_like(x)
    z = torch.empty_like(x)
    
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)

    gelu_and_sigmoid_kernel[grid](x, y, z, n, BLOCK_SIZE=1024)
    
    # Return the combined results
    return y, z
