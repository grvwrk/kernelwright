import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def sigmoid_kernel(
    x_ptr, y_ptr,
    rows: tl.constexpr, cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    x = tl.load(x_ptr + row * cols + col)
    one = tl.float32(1.0)
    e_x = tl.exp(-x)
    y = one / (one + e_x)
    tl.store(y_ptr + row * cols + col, y)

def solution(x):
    rows, cols = x.shape
    x = x.contiguous()
    y = torch.empty_like(x)
    BLOCK_SIZE = 32
    grid = (triton.cdiv(rows, BLOCK_SIZE), triton.cdiv(cols, BLOCK_SIZE))
    sigmoid_kernel[grid](x, y, rows, cols, BLOCK_SIZE)
    return y
