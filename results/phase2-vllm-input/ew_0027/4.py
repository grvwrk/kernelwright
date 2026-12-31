import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

# define the triton kernel
@triton.jit
def gelu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    g, x = x.relu(x), x.sigmoid()
    g = (0.044715 * (g * g * g) + 0.797885 * x)
    g = x * g
    tl.store(out_ptr + offsets, g, mask=mask)

# define the python function to launch the triton kernel
def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
