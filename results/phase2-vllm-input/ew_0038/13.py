import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # relu(x)
    relu_result = tl.maximum(x, 0.0)
    
    # relu_result ** 2
    squared_relu_result = relu_result * relu_result
    
    # -squared_relu_result
    negated_squared_relu_result = -squared_relu_result
    
    # torch.minimum(negated_squared_relu_result, x)
    min_result = tl.minimum(negated_squared_relu_result, x)
    
    # torch.tanh(min_result)
    tanh_result = tl.tanh(min_result)
    
    tl.store(out_ptr + offsets, tanh_result, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
