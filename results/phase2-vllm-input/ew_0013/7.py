import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    offset = offsets[0]
    x_minus = x[offset:offset + 1]
    x_plus = x[offset + 1:offset + 2]
    x_minus_squared = tl.square(x_minus)
    x_plus_plus = 1.0 + x_plus
    x_plus_minus_half_plus = x_plus_plus * 0.5
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    mask_1 = x_plus_plus < 1.0
    mask_2 = x_plus_plus >= 1.0
    x_plus_minus_half_plus = tl.where(mask_1, x_plus_minus_half_plus, x_plus_plus)
    x_plus_minus_half_plus = tl.where(mask_2, x_plus_minus_half_plus, 0.0)
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus = x_plus_minus_half_plus * x_plus_plus
    x_plus_minus_half_plus =
