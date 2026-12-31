import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_sigmoid_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    gelu_value = x * 0.5 * (1.0 + tl.erf(x / (tl.sqrt(2.0))))
    sigmoid_value = 1.0 / (1.0 + tl.exp(-x))
    out = gelu_value + sigmoid_value
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)  # Adjusted block size based on performance
    gelu_sigmoid_kernel[grid](x, out, n, BLOCK_SIZE=1024)  # Increase BLOCK_SIZE for better performance
    return out
