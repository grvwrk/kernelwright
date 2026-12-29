import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def _ref_kernel(
    x_ptr, y_ptr, output_ptr,
    rows, cols,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    x_val = tl.load(x_ptr + row * cols + col)
    y_val = tl.load(y_ptr + row * cols + col)
    output_val = x_val * y_val
    tl.store(output_ptr + row * cols + col, output_val)

def solution(x, y):
    rows, cols = x.shape
    output = torch.empty_like(x)
    grid = (triton.cdiv(rows, BLOCK_SIZE), triton.cdiv(cols, BLOCK_SIZE))
    _ref_kernel[grid](x, y, output, rows, cols, BLOCK_SIZE=32)
    return output
