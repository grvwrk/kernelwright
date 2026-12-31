import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)

    relu_x_squared = tl.maximum(0.0, x ** 2)
    relu_x_squared_inv = 1 / relu_x_squared if relu_x_squared > 0 else 0
    relu_x_squared_inv_scaled = relu_x_squared_inv * 0.5

    min_val = tl.minimum(0.0, x)
    max_of_f = relu_x_squared_inv_scaled - relu_x_squared_inv_scaled * (-min_val) + relu_x_squared_inv_scaled
    ref_result = tl.tanh(max_of_f)

    tl.store(out_ptr + offsets, ref_result, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
