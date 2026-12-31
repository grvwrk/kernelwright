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
    x_gelu = x + 0.0
    x_gelu = x_gelu - 0.02083333333333333x_gelu * x_gelu * x_gelu
    x_gelu = x_gelu * (1.0 + 0.0450246914628095x_gelu * x_gelu)
    x_ref = x - x_gelu
    tl.store(out_ptr + offsets, x_ref, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
