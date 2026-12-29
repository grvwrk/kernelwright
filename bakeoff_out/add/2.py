import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(
    x_ptr, y_ptr, out_ptr, rows, cols, 
    BLOCK_SIZE: tl.constexpr, ROW_STRIDE: tl.constexpr, COL_STRIDE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    row = pid // (COLS // BLOCK_SIZE)
    col = pid % (COLS // BLOCK_SIZE)
    x_idx = row * ROW_STRIDE + col * COL_STRIDE
    y_idx = row * ROW_STRIDE + col * COL_STRIDE
    out_idx = row * ROW_STRIDE + col * COL_STRIDE
    x_val = tl.load(x_ptr + x_idx)
    y_val = tl.load(y_ptr + y_idx)
    out_val = x_val + y_val
    tl.store(out_ptr + out_idx, out_val)

def solution(x, y):
    rows, cols = x.shape
    BLOCK_SIZE = 32
    ROW_STRIDE = cols
    COL_STRIDE = 1
    grid = lambda meta: (triton.cdiv(rows, BLOCK_SIZE), triton.cdiv(cols, BLOCK_SIZE * COL_STRIDE))
    out = torch.empty_like(x)
    ref_kernel[grid, (BLOCK_SIZE,)](x, y, out, rows, cols, BLOCK_SIZE, ROW_STRIDE, COL_STRIDE)
    return out
