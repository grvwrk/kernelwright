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
    with triton.ops.fused_tanh_gelu():
        tanh_gelu_x = tl.ops.fused_tanh_gelu()(x)
    tanh_gelu_x_abs = tl.ops.abs()(tanh_gelu_x)
    tanh_gelu_x_abs_tanh = tl.ops.tanh()(tanh_gelu_x_abs)
    result = tl.ops.mul()(tanh_gelu_x_abs_tanh, y)
    tl.store(out_ptr + offsets, result, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
