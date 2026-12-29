import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def sigmoid_kernel(
    x_ptr, 
    output_ptr, 
    rows, 
    cols, 
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    row = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col = tl.arange(0, BLOCK_SIZE)
    mask = row < rows and col < cols
    x = tl.load(x_ptr + row * cols + col, mask=mask)
    e_x = tl.exp(x)
    output = e_x / (1 + e_x)
    tl.store(output_ptr + row * cols + col, output, mask=mask)


def solution(x):
    rows, cols = x.shape
    output = torch.empty_like(x)
    BLOCK_SIZE = 32
    grid = (triton.cdiv(rows, BLOCK_SIZE), triton.cdiv(cols, BLOCK_SIZE))
    sigmoid_kernel[grid](x, output, rows, cols, BLOCK_SIZE=BLOCK_SIZE)
    return output
