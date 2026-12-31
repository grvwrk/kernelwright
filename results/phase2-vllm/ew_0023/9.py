import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, y_ptr, out_ptr, N: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tx_min_tanh = tl.minimum(tl.tanh(x), -y)
    tl.store(out_ptr + offsets, tx_min_tanh, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    N = x.numel()
    grid = (triton.cdiv(N, 1024),)
    ref_kernel[grid](x, y, out, N, BLOCK_SIZE=1024)
    return out
