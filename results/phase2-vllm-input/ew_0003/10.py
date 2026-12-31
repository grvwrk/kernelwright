import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    neg_x = -x
    neg_x_gelu = tl.where(
        neg_x < -1.0, neg_x * neg_x * (12.0 / 7.0) + 2.0 / 7.0,
        -neg_x * neg_x * (6.0 / 5.0) - 1.0 / 2.0
    )
    pos_x = x.relu()
    pos_x_gelu = pos_x + 0.5 * pos_x.pow(3)
    out = tl.where(x < 0.0, neg_x_gelu, pos_x_gelu)
    tl.store(out_ptr + offsets, out, mask=mask)

def ref(x):
    return torch.minimum(x, torch.abs(torch.nn.functional.gelu(x)))

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
