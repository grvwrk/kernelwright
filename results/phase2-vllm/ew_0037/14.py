import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def silu_ref_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    relu = tl.relu(x)
    relu_squared = relu * relu
    silu_scaled = relu_squared + x
    silu_val = tl.sigmoid(silu_scaled)
    tl.store(out_ptr + offsets, silu_val, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    silu_ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
