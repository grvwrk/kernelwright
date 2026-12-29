import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(
    x_ptr, y_ptr, output_ptr,
    rows, cols,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    row = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col = tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + row[:, None] * cols + col)
    y = tl.load(y_ptr + row[:, None] * cols + col)
    output = x * y
    tl.store(output_ptr + row[:, None] * cols + col, output)

def solution(x, y):
    rows, cols = x.shape
    output = torch.empty_like(x)
    grid = lambda meta: (triton.cdiv(rows, meta['BLOCK_SIZE']), 1)
    ref_kernel[grid](x, y, output, rows, cols, BLOCK_SIZE=32)
    return output
