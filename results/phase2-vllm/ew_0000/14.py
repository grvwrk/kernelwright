import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def tanh_ref_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # Compute minimum and maximum values
    min_val = tl.min(x, mask=mask)
    max_val = tl.max(x, mask=mask)
    # Apply minimum and maximum constraints
    x_clamped = tl.where(max_val < 1.71573, min_val, max_val)
    # Compute gelu function
    gelu_coeffs = 0.5 * (1.0 + 1.0 / (tl.erf(x_clamped / 1.41421) + 1.0))
    x_gelu = x_clamped * gelu_coeffs
    # Apply tanh function
    out = tl.tanh(x_gelu, mask=mask)
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    tanh_ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
