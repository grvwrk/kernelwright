import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_kernel(
    x_ptr,          # *ptr to the input tensor
    output_ptr,     # *ptr to the output tensor
    rows,           # int32: number of rows
    cols,           # int32: number of columns
    BLOCK_SIZE: tl.constexpr,  # block size
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    x = tl.load(x_ptr + row * cols + col)
    # Approximation of gelu(x) using erf
    coeff_1 = 0.044715
    coeff_2 = 0.342145
    coeff_3 = 0.01454
    coeff_4 = 0.770858
    coeff_5 = 0.180621
    coeff_6 = 0.235389
    erf_val = coeff_1 * x + coeff_2 * x * x * x + coeff_3 * x * x * x * x * x + \
              coeff_4 * x * x * x * x * x * x + coeff_5 * x * x * x * x * x * x * x
    gelu_val = 0.5 * (x + (1.0 + erf_val) * 0.5 * tl.sqrt(2.0 / tl.math.pi))
    tl.store(output_ptr + row * cols + col, gelu_val)

def solution(x):
    x = x.contiguous()
    output = torch.zeros_like(x)
    grid = (triton.cdiv(x.shape[0], BLOCK_SIZE), triton.cdiv(x.shape[1], BLOCK_SIZE))
    gelu_kernel[grid](x, output, x.shape[0], x.shape[1], BLOCK_SIZE=128)
    return output
