import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    # Load from x into registers
    x = tl.load(x_ptr + offsets, mask=mask)

    # Maximum function
    max_val = tl.maximum(x, x)
    max_val = tl.maximum(max_val, x)

    # Gelu function
    gelu_val = x * 0.5 * (1.0 + tl.tanh(x * (1.702 + 0.105 * x * x)))

    # Minimum function
    min_val = tl.minimum(max_val, gelu_val)
    min_val = tl.minimum(min_val, x)

    # Tanh function
    tanh_val = tl.tanh(min_val)

    # Store the result
    tl.store(out_ptr + offsets, tanh_val, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
