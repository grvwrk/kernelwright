import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_ref_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    neg_x = -x
    relu_val = tl.relu(neg_x)
    exp_val = tl.exp(relu_val)
    gelu_val = (relu_val * (2.0 * exp_val + 1.0) - 2.0) / (4.0 * exp_val + 3.0)
    tl.store(out_ptr + offsets, gelu_val, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
