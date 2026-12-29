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
    one = tl.f32(1.0)
    exp_x = tl.exp(x)
    denom = one + exp_x
    sigmoid_x = exp_x / denom
    tl.store(out_ptr + offsets, x * sigmoid_x, mask=mask)

@triton.jit
def ref_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    sigmoid_x = tl.zeros_like(x)
    sigmoid_kernel[grid](x_ptr, sigmoid_x.to(torch.float32), n_elements, BLOCK_SIZE=BLOCK_SIZE)
    tl.store(out_ptr + offsets, x * sigmoid_x, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
