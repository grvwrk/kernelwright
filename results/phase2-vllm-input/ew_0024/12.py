import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    input_value = -(x) - y
    first_gelu = 0.5 * input_value * (1.0 + tl.tanh(input_value / 3.0 + 0.044715))
    second_gelu = 0.5 * first_gelu * (1.0 + tl.tanh(first_gelu / 3.0 + 0.044715))
    tl.store(out_ptr + offsets, second_gelu, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
