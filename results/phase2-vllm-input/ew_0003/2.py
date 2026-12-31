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
    
    # Compute absolute value using manually implemented activation
    def gelu(x):
        return 0.5 * x * (1 + tl.tanh(tl.cosh(0.797885 * x - 0.134897 * tl.sqrt(tl.square(x)))))

    abs_x = tl.load(x_ptr + offsets, mask=mask)
    abs_x_gelu = gelu(abs_x)
    
    # Minimum
    out = tl.minimum(x, abs_x_gelu)
    
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
