import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_tanh_abs_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)

    # Calculate tanh, abs, and gelu
    tanh_abs = tl.tanh(x) * tl.abs(x)
    gelu = 0.5 * tanh_abs * (1.0 + tl.erf(tanh_abs / 1.414))

    tl.store(out_ptr + offsets, gelu, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_tanh_abs_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
