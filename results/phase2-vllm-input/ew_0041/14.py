import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    silu_result = tl.nn.silu(x) - y
    gelu_result = tl.nn.functional.gelu(silu_result)
    tanh_result = tl.tanh(gelu_result)
    tl.store(out_ptr + offsets, tanh_result, mask=mask)

def solution(input_x, input_y):
    input_x = input_x.contiguous()
    input_y = input_y.contiguous()
    out = torch.empty_like(input_x)
    n = input_x.numel()
    grid = (triton.cdiv(n, triton.BLOCK_SIZE),)
    ref_kernel[grid](input_x, input_y, out, n, BLOCK_SIZE=triton.BLOCK_SIZE)
    return out
