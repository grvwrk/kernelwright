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
    masked_x = -x[tl.where(mask)]
    relu = tl.where(masked_x < 0, 0, masked_x)
    gelu = 0.5 * relu * (1 + tl.math.tanh(0.79788416 * relu + 0.044715 * relu * relu))
    tl.store(out_ptr + offsets, gelu, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_relu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
