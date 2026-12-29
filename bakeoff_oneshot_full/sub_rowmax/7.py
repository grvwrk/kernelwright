import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def max_kernel(x_ptr, max_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    max_val = tl.max(x, mask=mask)
    tl.store(max_ptr + pid, max_val)

@triton.jit
def sub_max_kernel(x_ptr, max_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    max_val = tl.load(max_ptr + pid)
    tl.store(out_ptr + offsets, x - max_val, mask=mask)

def solution(x):
    x = x.contiguous()
    max_out = torch.empty(x.shape[0], device='cuda')
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    max_kernel[grid](x, max_out, n, BLOCK_SIZE=1024)
    out = torch.empty_like(x)
    sub_max_kernel[grid](x, max_out, out, n, BLOCK_SIZE=1024)
    return out
