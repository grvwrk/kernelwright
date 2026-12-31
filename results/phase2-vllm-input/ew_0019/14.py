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
    relu = x.relu()
    neg_x = -relu
    neg_x_sq = neg_x * neg_x
    sqrt_neg_x_sq = neg_x_sq.sqrt()
    eps = 1e-8
    sqrt_neg_x_sq += eps
    sigmoid = (1.0 + sqrt_neg_x_sq) / (2.0 * sqrt_neg_x_sq + 1.0)
    gelu = relu * sigmoid
    tl.store(out_ptr + offsets, gelu, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_relu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
