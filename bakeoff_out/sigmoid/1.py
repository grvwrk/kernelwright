import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def sigmoid_kernel(x_ptr, y_ptr, N, C, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    row = pid // (C // BLOCK_SIZE)
    col = pid % (C // BLOCK_SIZE)
    x = tl.load(x_ptr + row * C + col)
    y = 1 / (1 + tl.exp(-x))
    tl.store(y_ptr + row * C + col, y)

def solution(x):
    rows, cols = x.shape
    BLOCK_SIZE = 32
    grid = lambda meta: (triton.cdiv(rows, BLOCK_SIZE), triton.cdiv(cols, BLOCK_SIZE))
    y = torch.empty_like(x)
    sigmoid_kernel[grid](x, y, rows, cols, BLOCK_SIZE=BLOCK_SIZE)
    return y
