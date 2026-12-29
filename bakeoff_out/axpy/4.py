import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(
    x_ptr, y_ptr, output_ptr,
    rows: tl.int32, cols: tl.int32,
    BLOCK_SIZE: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    x = x_ptr[row * cols + col] * 2.0
    y = y_ptr[row * cols + col]
    output_ptr[row * cols + col] = x + y

def solution(x, y):
    rows, cols = x.shape
    output = torch.zeros_like(x)
    num_blocks = (rows * cols + BLOCK_SIZE - 1) // BLOCK_SIZE
    ref_kernel[triton.grid(num_blocks, num_blocks)](x, y, output, rows, cols, BLOCK_SIZE=32)
    return output
