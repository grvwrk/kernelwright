import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(
    x_ptr, y_ptr, out_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    x = tl.load(x_ptr + row * n_cols + col)
    y = tl.load(y_ptr + row * n_cols + col)
    out = 2.0 * x + y
    tl.store(out_ptr + row * n_cols + col, out)

def solution(x, y):
    rows, cols = x.shape
    out = torch.empty_like(x)
    grid = (triton.cdiv(rows, BLOCK_SIZE), triton.cdiv(cols, BLOCK_SIZE))
    ref_kernel[grid](x, y, out, rows, cols, BLOCK_SIZE=32)
    return out
