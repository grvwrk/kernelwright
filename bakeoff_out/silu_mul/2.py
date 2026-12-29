import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def silu_kernel(
    x_ptr, y_ptr, output_ptr,
    rows, cols,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(axis=0)
    col = tl.program_id(axis=1)
    x_idx = row * cols + col
    y_idx = row * cols + col

    x = tl.load(x_ptr + x_idx)
    y = tl.load(y_ptr + y_idx)
    output = x * (1.0 + x) / 2.0 * y
    tl.store(output_ptr + x_idx, output)

def solution(x, y):
    rows, cols = x.shape
    output = torch.zeros_like(x)
    grid = lambda meta: (triton.cdiv(rows, meta['BLOCK_SIZE']), triton.cdiv(cols, meta['BLOCK_SIZE']))
    silu_kernel[grid](x, y, output, rows, cols, BLOCK_SIZE=128)
    return output
