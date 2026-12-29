import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def triton_ref_kernel(
    x_ptr, y_ptr, out_ptr,
    rows, cols,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    if row >= rows or col >= cols:
        return
    x_val = tl.load(x_ptr + row * cols + col)
    y_val = tl.load(y_ptr + row * cols + col)
    out_val = 2.0 * x_val + y_val
    tl.store(out_ptr + row * cols + col, out_val)


def solution(x, y):
    rows, cols = x.shape
    grid = (tl.cdiv(rows, BLOCK_SIZE), tl.cdiv(cols, BLOCK_SIZE))
    out = torch.empty_like(x)
    triton_ref_kernel[grid](x, y, out, rows, cols, BLOCK_SIZE=32)
    return out
