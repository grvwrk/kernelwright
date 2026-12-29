import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def sigmoid_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x_exp = -x
    x_exp -= tl.min(x_exp, tl.tensor(-700, dtype=x_exp.dtype))  # Avoid overflow
    x_exp = tl.exp(x_exp)
    one_plus_x_exp = 1.0 + x_exp
    out = 1.0 / one_plus_x_exp
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    sigmoid_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
