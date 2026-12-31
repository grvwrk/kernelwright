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
    
    # Implement torch.nn.functional.gelu(x)
    gelu_x = x * 0.5 * (1.0 + x * tl.cosh(x * 0.1487566021138194 / 2.0))
    
    # Implement torch.maximum(torch.minimum(x, gelu_x), x)
    min_x_gelu_x = tl.minimum(x, gelu_x)
    max_min_x_gelu_x_x = tl.maximum(min_x_gelu_x, x)
    
    # Store the result
    tl.store(out_ptr + offsets, max_min_x_gelu_x_x, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
