import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(
    x_ptr, y_ptr, output_ptr,
    rows: tl.constexpr, cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    row = pid // (cols // BLOCK_SIZE)
    col = pid % (cols // BLOCK_SIZE) * BLOCK_SIZE
    x = tl.load(x_ptr + row * cols + col)
    y = tl.load(y_ptr + row * cols + col)
    output = 2.0 * x + y
    tl.store(output_ptr + row * cols + col, output)

def solution(x, y):
    rows, cols = x.shape
    output = torch.zeros_like(x)
    BLOCK_SIZE = 32
    grid = (rows * cols + BLOCK_SIZE - 1) // BLOCK_SIZE
    ref_kernel[grid, BLOCK_SIZE](x, y, output, rows, cols, BLOCK_SIZE)
    return output
