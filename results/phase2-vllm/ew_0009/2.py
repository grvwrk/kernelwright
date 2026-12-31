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
    
    # Implement the GELU function manually
    x_exp = 2 * x
    exp = x_exp * x_exp
    tmp = 1.0 / (exp + 1.0)
    tmp = x_exp * tmp * (1.0 + 0.0447210109 * exp)
    tmp = x_exp * tmp * (1.0 + 0.00447210109 * exp)
    tmp = x_exp * tmp * (1.0 + 0.000136204467 * exp)
    tmp = x_exp * tmp * (1.0 + 0.00000264115738 * exp)
    tmp = x_exp * tmp * (1.0 + 0.0000000284371336 * exp)
    tmp = x_exp * tmp * (1.0 + 0.0000000008377375 * exp)
    tmp = x_exp * tmp * (1.0 + 0.0000000001385856 * exp)
    tmp = x_exp * tmp * (1.0 + 0.0000000000173973 * exp)
    tmp = x_exp * tmp * (1.0 + 0.0000000000026544 * exp)
    tmp = x_exp * tmp * (1.0 + 0.0000000000004021 * exp)
    tmp = x_exp * tmp * (1.0 + 0.0000000000000555 * exp)
    tmp = x_exp * tmp * (1.0 + 0.0000000000000076 * exp)
    tmp = x_exp * tmp * (1.0 + 0.0000000000000011 * exp)
    tmp = x_exp * tmp * (1.0 + 0.0000000000000001 * exp)
    tmp = x_exp * tmp * (1.0 + 0.00000000000000005 * exp)
    tmp = x_exp * tmp * (1.0 + 0.000000000000000005 * exp)
    tmp = x_exp * tmp * (1.0 + 0.000000000000000001 * exp)
    tmp = x_exp * tmp * (1.0 + 0.0000000000000000005 * exp)
    tmp = x_exp * tmp * (1.0 + 0.00000000000000000005 * exp)
    tmp = x_exp * tmp * (1.0 + 0.00000000000000000001 * exp)
    tmp = x_exp * tmp * (1.0 + 0.000000000000000000005 * exp)
    tmp = x_exp * tmp * (1.0 + 0.0000000000000000000005 * exp)
    tmp = x_exp * tmp * (1.0 + 0.0000000000000000000001 * exp)
    tmp = x_exp * tmp * (1.0 + 0.00000000000000000000005 * exp)
    tmp = x_exp * tmp * (1.0 + 0.000000000000000000000005 * exp)
    tmp = x_exp * tmp * (1.0 + 0.000000000000000000000001 * exp)
    tmp = x_exp * tmp * (1.0 + 0.0000000000000000000000005 * exp)
    tmp = x_exp * tmp * (1.0 + 0.00000000000000000000000005 * exp)
    tmp = x_exp * tmp * (1.0 + 0.00000000000000000000000001 * exp)
    tmp = x_exp * tmp * (1.0 + 0.000000000000000000000000005 * exp)
    tmp = x_exp * tmp * (1.0 + 0.0000000000000000000000000005 * exp)
    tmp = x_exp * tmp * (1.0 + 0.0000000000000000000000000001 * exp)
    tmp = x_exp * tmp * (1.0 + 0.00000000000000000000000000005 * exp)
    tmp = x_exp * tmp * (1.0 + 0.000000000000000000000000000005 * exp)
    tmp = x_exp * tmp * (1.0 + 0.000000000000000000000000000001 * exp)
    tmp = x_exp * tmp * (1.0 + 0.0000000000000000
