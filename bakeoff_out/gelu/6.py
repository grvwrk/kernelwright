import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_kernel(
    x_ptr, out_ptr,
    rows, cols,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    row = pid * BLOCK_SIZE
    col = tl.program_id(axis=1)
    x = tl.load(x_ptr + row * cols + col)
    
    # Compute GELU using the approximation: GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))
    alpha = 0.044715
    beta = tl.sqrt(2.0 / tl.f32(3.14159))
    tanh_val = tl.tanh(beta * (x + alpha * x ** 3))
    out = 0.5 * x * (1 + tanh_val)
    
    tl.store(out_ptr + row * cols + col, out)


def solution(x):
    rows, cols = x.shape
    x = x.contiguous()
    out = torch.empty_like(x)
    
    # Define grid and block sizes
    BLOCK_SIZE = 128
    grid = (tl.cdiv(rows, BLOCK_SIZE), tl.cdiv(cols, BLOCK_SIZE))
    block = (BLOCK_SIZE, BLOCK_SIZE, 1)
    
    # Launch the kernel
    gelu_kernel[grid, block](x, out, rows, cols)
    
    return out
