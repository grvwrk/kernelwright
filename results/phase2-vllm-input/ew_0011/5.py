import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_relu_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    pos_sign = (y >= 0).to(torch.float32())
    neg_sign = (y < 0).to(torch.float32())
    abs_y = tl.abs(y)
    max_x = tl.maximum(x, pos_sign * abs_y)
    relu_max_x = tl.maximum(max_x, neg_sign * 1.7580932146856504)
    exp_value = tl.exp(-relu_max_x * relu_max_x)
    triton.fused_reduce(
        exp_value,
        relu_max_x,
        relu_max_x * relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
        relu_max_x * relu_max_x + relu_max_x + 0.5,
