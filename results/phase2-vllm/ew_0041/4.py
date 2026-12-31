import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

# Define the kernel for the reduce operation
@triton.jit
def silu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    x_silu = tl.lang.silu(x)
    out = tl.lang.gelu(x_silu - y)
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    silu_kernel[grid](x, out, y, BLOCK_SIZE=1024)
    return out
