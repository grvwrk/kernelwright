import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)

    # Compute |x| and tanh(|x|)
    abs_x = tl.select(x >= 0, x, -x)
    tanh_abs_x = tl.tanh(abs_x)

    # Compute tanh(|x|) * sigmoid(x)
    sig_x = 1.0 / (1.0 + tl.exp(-abs_x))
    result = tanh_abs_x * sig_x

    # Apply sign(x) to the result
    sign_x = tl.select(x >= 0, 1, -1)
    tl.store(out_ptr + offsets, result * sign_x, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_tanh_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
