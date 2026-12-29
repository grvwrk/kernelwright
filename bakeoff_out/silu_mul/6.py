import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def silu_kernel(x_ptr, y_ptr, output_ptr, n, m, ROWS, COLS):
    pid = tl.program_id(axis=0)
    row = pid // (m // ROWS)
    col = pid % (m // ROWS)
    x_idx = row * COLS + col
    y_idx = row * COLS + col
    output_idx = row * COLS + col
    x = tl.load(x_ptr + x_idx)
    y = tl.load(y_ptr + y_idx)
    silu_x = x * (1 + tl.exp(-x))
    tl.store(output_ptr + output_idx, silu_x * y)

def solution(x, y):
    rows, cols = x.shape
    m = cols
    ROWS, COLS = 128, 128
    grid = (triton.cdiv(rows * m, ROWS * COLS),)
    output = torch.zeros_like(x)
    silu_kernel[grid](x, y, output, rows, m, ROWS, COLS)
    return output
