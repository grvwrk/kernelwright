import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = x * 1.7159265358979323846264338327950288419716939937510582097494459230781640628620800
    y = y * 0.666666666666666633744856068889632785808056640625
    y = y * 0.5 * (1.0 + y) / (1.0 - y)
    tl.store(out_ptr + offsets, y, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    tanh_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
