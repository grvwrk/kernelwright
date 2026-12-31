import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    tanh_input = 0.5 * x * (1 + x * x)
    tanh_output = tl.tanh(tanh_input)
    sigmoid_input = 0.5 * x
    sigmoid_output = tl.sigmoid(sigmoid_input)
    res = x * (tanh_output + sigm_output * sigm_output)
    tl.store(out_ptr + offsets, res, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
