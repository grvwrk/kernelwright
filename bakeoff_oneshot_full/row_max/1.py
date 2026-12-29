import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def max_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    out = tl.tensor(-float("inf"), dtype=tl.float32)
    for i in range(BLOCK_SIZE):
        out = tl.maximum(out, x[i])
    tl.store(out_ptr + pid, out)

def solution(x):
    x = x.contiguous()
    out = torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device)
    n = x.numel() // x.shape[-1]
    grid = (triton.cdiv(n, 1024),)
    max_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
