import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_relu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # Compute -(x)
    x_neg = -x
    
    # Compute relu(-(x))
    relu = tl.where(x_neg > 0, x_neg, 0.0)
    
    # Compute gelu(relu(-(x)))
    gelu = 0.5 * relu * (1 + tl.erf(0.7071067811865476 * relu))
    
    tl.store(out_ptr + offsets, gelu, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_relu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
