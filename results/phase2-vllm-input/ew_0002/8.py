import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    
    abs_x = tl.where(x > 0, x, -x)
    gelu = tl.where(abs_x < 0.04, 0.5 * abs_x * (1 + abs_x / 3), (1 + 0.05 * abs_x * (1 + abs_x / 3)) * torch.exp(-tl.log1p(abs_x * abs_x) / 2))
    tanh = torch.tanh(gelu)
    result = tanh * y
    
    tl.store(out_ptr + offsets, result, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
