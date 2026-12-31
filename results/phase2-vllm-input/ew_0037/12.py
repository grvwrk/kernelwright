import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def silu_relu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offsets, mask=offsets < n_elements)
    relu_x = tl.maximum(x, 0.0)
    relu_x_squared = relu_x * relu_x
    result = relu_x_squared + x
    silu_x = result * tl.nn.functional.silu(result)
    tl.store(out_ptr + offsets, silu_x, mask=offsets < n_elements)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    silu_relu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
