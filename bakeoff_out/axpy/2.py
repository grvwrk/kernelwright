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
    row = pid // (cols // COL_STRIDE)
    col = pid % (cols // COL_STRIDE)
    x = tl.load(x_ptr + row * ROW_STRIDE + col * COL_STRIDE)
    y = tl.load(y_ptr + row * ROW_STRIDE + col * COL_STRIDE)
    out = 2.0 * x + y
    tl.store(out_ptr + row * ROW_STRIDE + col * COL_STRIDE, out)

def solution(x, y):
    rows, cols = x.shape
    BLOCK_SIZE = 128
    grid = ((rows - 1) // BLOCK_SIZE + 1, (cols - 1) // BLOCK_SIZE + 1)
    block = (BLOCK_SIZE, 1, 1)
    out = torch.empty_like(x)
    ref_kernel[grid, block](x, y, out, rows, cols, BLOCK_SIZE, ROW_STRIDE=rows, COL_STRIDE=1)
    return out
