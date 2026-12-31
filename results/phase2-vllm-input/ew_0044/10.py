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
    
    # Compute relu(y)
    relu_y = tl.where(y < 0, 0.0, y)
    relu_y = tl.where(relu_y < 0, 0.0, relu_y)
    
    # Compute relu(relu_y)
    double_relu_y = tl.where(relu_y < 0, 0.0, relu_y)
    double_relu_y = tl.where(double_relu_y < 0, 0.0, double_relu_y)
    
    # Compute (x * double_relu_y) ** 2
    result = x * double_relu_y
    result = result * result
    
    tl.store(out_ptr + offsets, result, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)

    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)

    return out
