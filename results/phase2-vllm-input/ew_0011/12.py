import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_max_abs_relu_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    abs_y = tl.abs(y)
    relu_y = tl.maximum(abs_y, 0.0)
    max_x_y = tl.maximum(x, relu_y)
    final_result = tl.gelu(max_x_y)
    tl.store(out_ptr + offsets, final_result, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_max_abs_relu_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
