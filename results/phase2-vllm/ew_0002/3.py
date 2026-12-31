import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    abs_x = tl.abs(x)
    tanh_abs_x = tl.tanh(abs_x)
    gelu_tanh_abs_x = tl.nn.functional.gelu(tanh_abs_x)
    y = tl.load(y_ptr + offsets, mask=mask)
    result = gelu_tanh_abs_x * y
    tl.store(y_ptr + offsets, result, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    n = min(x.numel(), y.numel())  # Ensure both tensors are of the same size
    out = torch.empty_like(x)
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, y, n, BLOCK_SIZE=1024)
    return out
