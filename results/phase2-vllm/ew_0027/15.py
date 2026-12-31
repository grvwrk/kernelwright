import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_kernel(
    x_ptr: tl.Pointer(tl.float32),
    out_ptr: tl.Pointer(tl.float32),
    n_elements: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # Apply the GELU function
    gelu_x = 0.5 * x * (1.0 + tl.erf(x * 0.87960471505246514))
    
    # Apply the - sign
    out = -gelu_x
    
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
