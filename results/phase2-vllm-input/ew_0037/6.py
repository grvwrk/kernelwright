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
    
    # Compute relu(x) ** 2
    relu_x_sqr = tl.sigmoid(x) ** 2
    
    # Compute (relu(x) ** 2 + x) * x
    part1 = relu_x_sqr * x
    part2 = x ** 2
    result = part1 + part2
    
    # Apply silu
    silu_result = tl.sigmoid(result)
    
    # Store the result
    tl.store(out_ptr + offsets, silu_result, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
