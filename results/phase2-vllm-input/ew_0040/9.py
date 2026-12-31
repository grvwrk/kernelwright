import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_add_sigmoid_kernel(x_ptr, out_gelu_ptr, out_sigmoid_ptr, out_total_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    gelu_val = x * 0.5 * (1 + x * x * x * x * x * x)
    sigmoid_val = 1 / (1 + tl.exp(-x))

    total_val = gelu_val + sigmoid_val

    tl.store(out_gelu_ptr + offsets, gelu_val, mask=mask)
    tl.store(out_sigmoid_ptr + offsets, sigmoid_val, mask=mask)
    tl.store(out_total_ptr + offsets, total_val, mask=mask)

def solution(x):
    x = x.contiguous()
    out_gelu = torch.empty_like(x)
    out_sigmoid = torch.empty_like(x)
    out_total = torch.empty_like(x)

    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_add_sigmoid_kernel[grid](x, out_gelu, out_sigmoid, out_total, n, BLOCK_SIZE=1024)

    return out_total
