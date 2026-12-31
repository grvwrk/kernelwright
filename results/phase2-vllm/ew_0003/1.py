import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

# Define the triton kernel
@triton.jit
def ref_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    gelu = x * (0.5 * (0.9984602111022394 + 0.09480740378715711 * x * x * x * x * x * x * x * x))
    abs_x = tl.abs(x)
    minimum = tl.minimum(x, abs_x * gelu)
    tl.store(out_ptr + offsets, minimum, mask=mask)

# Define the solution function
def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
