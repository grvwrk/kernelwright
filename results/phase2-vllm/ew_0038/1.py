import torch
import triton
import triton.language as tl

import torch
import triton

@triton.jit
def ref_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    relu_x = tl.maximum(0.0, x)
    squared_relu_x = relu_x * relu_x
    neg_squared_relu_x = -squared_relu_x
    x_min_neg_squared_relu_x = tl.minimum(x, neg_squared_relu_x)
    tanh_x_min_neg_squared_relu_x = tl.tanh(x_min_neg_squared_relu_x)
    tl.store(out_ptr + offsets, tanh_x_min_neg_squared_relu_x, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
