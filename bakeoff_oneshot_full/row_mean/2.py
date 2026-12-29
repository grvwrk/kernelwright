import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def mean_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x_sum = tl.sum(x, mask=mask)
    tl.store(out_ptr + pid, x_sum / tl.cdiv(n_elements, BLOCK_SIZE), mask=pid < 1)

def solution(x):
    x = x.contiguous()
    out = torch.empty(1, dtype=torch.float32, device=x.device)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    mean_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
