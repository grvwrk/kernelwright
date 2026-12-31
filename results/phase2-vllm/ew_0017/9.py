import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    out = tl.load(out_ptr + offsets, mask=mask)
    
    # Calculate the GELU function using the formula
    # gelu(x) = 0.5 * x * (1 + tanh(0.79788417 x))
    # We can approximate this using a polynomial fit
    # x * tanh(0.79788417 x) ~= 0.45954952 * x^3 + 0.25334557 * x^5 + ...
    # We use the first three terms for simplicity
    x_tanh = 0.45954952 * x * x * x + 0.25334557 * x * x * x * x * x + 0.032447982 * x * x * x * x * x * x
    gelu_y = 0.5 * y * (1 + x_tanh)
    
    # Calculate the absolute value of x
    abs_x = tl.abs(x)
    
    # Calculate the final output
    out = abs_x - gelu_y
    
    # Store the result
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
