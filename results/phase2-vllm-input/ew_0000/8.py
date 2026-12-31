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
    x = tl.load(x_ptr + offsets, mask=mask)

    # Compute minimum
    min_val = tl.min(x, mask=mask)

    # Compute maximum
    max_val = tl.max(x, mask=mask)

    # Apply gelu
    gelu_val = max_val * (0.5 * (1 + torch.tanh(max_val * (3.0 / 4.0) - 0.5)))

    # Compute tanh
    tanh_val = torch.tanh(min_val)

    # Combine results using torch.maximum and torch.minimum
    combined_val = tl.maximum(tanh_val, min_val)
    combined_val = tl.minimum(combined_val, x)
    combined_val = tl.maximum(combined_val, gelu_val)

    # Store the result
    tl.store(out_ptr + offsets, combined_val, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
