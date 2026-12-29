import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def sum_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    reduce = tl.sum(x, mask=mask)
    tl.store(out_ptr + pid, reduce, mask=tl.is_last_program(pid, n_elements // BLOCK_SIZE))

def solution(x):
    x = x.contiguous()
    out = torch.empty((x.shape[0],), dtype=torch.float32, device=x.device)
    n = x.shape[1]
    grid = (triton.cdiv(n, 1024),)
    sum_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
