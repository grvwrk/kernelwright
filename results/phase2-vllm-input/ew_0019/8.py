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
    relu_input = -x
    relu_output = tl.relu(relu_input)
    exp_out = tl.exp(relu_output)
    gelu_out = 0.5 * relu_output * (1 + exp_out) + 0.5 * relu_output * exp_out
    tl.store(out_ptr + offsets, gelu_out, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
