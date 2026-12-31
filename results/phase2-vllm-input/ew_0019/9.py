import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_relu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    masked_x = -x
    relu_mask = masked_x > 0
    relu_val = masked_x * relu_mask
    exp_mask = masked_x < 0
    exp_val = masked_x * exp_mask * (1 + masked_x * masked_x)
    gelu_val = relu_val + 0.5 * exp_val
    tl.store(out_ptr + offsets, gelu_val, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_relu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
