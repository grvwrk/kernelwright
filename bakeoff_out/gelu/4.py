import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_kernel(x_ptr, output_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(axis=0)
    col = tl.program_id(axis=1)
    row_start = row * BLOCK_SIZE
    row_end = row_start + BLOCK_SIZE
    col_start = col * BLOCK_SIZE
    col_end = col_start + BLOCK_SIZE

    x = tl.load(x_ptr + row_start * cols + col_start)
    cdf = 0.5 * (1.0 + tl.math.erf(x / 1.41421356237))
    output = x * cdf
    tl.store(output_ptr + row_start * cols + col_start, output)

def solution(x):
    rows, cols = x.shape
    x = x.contiguous()
    output = torch.empty_like(x)
    grid = lambda meta: (triton.cdiv(rows, meta['BLOCK_SIZE']), triton.cdiv(cols, meta['BLOCK_SIZE']))
    gelu_kernel[grid, (BLOCK_SIZE, BLOCK_SIZE, 1)](x, output, rows, cols, BLOCK_SIZE=32)
    return output
