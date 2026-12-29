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
    m = row[:, None] < rows
    n = col[None, :] < cols
    x = tl.load(x_ptr + row[:, None] * cols + col[None, :], mask=m & n, eviction_policy="lru")
    y = tl.load(y_ptr + row[:, None] * cols + col[None, :], mask=m & n, eviction_policy="lru")
    output = x + y
    tl.store(output_ptr + row[:, None] * cols + col[None, :], output, mask=m & n)

def solution(x, y):
    rows, cols = x.shape
    output = torch.zeros_like(x)
    BLOCK_SIZE = 16
    grid = lambda meta: (triton.cdiv(rows, meta['BLOCK_SIZE']), triton.cdiv(cols, meta['BLOCK_SIZE']))
    ref_kernel[grid](x, y, output, rows, cols, BLOCK_SIZE=BLOCK_SIZE)
    return output
