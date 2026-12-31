import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    # Compute gelu(x) using its formula: 0.5 * x * (1 + tanh(0.5 * x))
    x_plus_half_x = x + 0.5 * x
    tanh_part = tl.tanh(x_plus_half_x)
    gelu_part = 0.5 * x * tanh_part
    # Use the mask to apply the result only where the operation is valid
    tl.store(out_ptr + offsets, gelu_part, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
