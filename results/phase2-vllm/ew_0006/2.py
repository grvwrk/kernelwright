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
    
    # Compute ReLU(y)
    relu_y = tl.maximum(y, tl.zeros_like(y))
    
    # Compute silu(relu_y)
    silu_relu_y = relu_y * (1.0 + tl.sigmoid(relu_y))
    
    # Compute x + silu(relu_y)
    sum_xy = x + silu_relu_y
    
    # Compute sigmoid(sum_xy)
    sigmoid_sum_xy = tl.sigmoid(sum_xy)
    
    tl.store(out_ptr + offsets, sigmoid_sum_xy, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = min(x.numel(), y.numel())
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
