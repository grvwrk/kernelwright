import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_relu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # Compute relu and -x
    relu_x = tl.maximum(0.0, x)
    neg_x = -x
    
    # Compute gelu
    a = -0.79788416664940923
    b = 0.044715045355444246
    c = 0.13414353554442452
    d = 0.067085076272413795
    e = 0.010320851032085103
    f = 0.0014593544593544593

    gelu_a = a * neg_x + b
    gelu_b = c * neg_x * neg_x + d
    gelu_c = e * neg_x * neg_x * neg_x + f
    gelu_d = 0.5 * neg_x * neg_x * neg_x * neg_x

    gelu = tl.exp(gelu_a) * (tgilu_b + tl.exp(gelu_c) * (gelu_d + tl.exp(gelu_e)))

    # Combine relu and gelu
    out = relu_x + gelu

    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_relu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
