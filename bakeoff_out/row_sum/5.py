import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(
    x,
    output,
    rows: tl.int32,
    cols: tl.int32,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(axis=0)
    col = tl.program_id(axis=1)
    block_row = tl.arange(0, BLOCK_SIZE)
    block_col = tl.arange(0, BLOCK_SIZE)
    m = row * BLOCK_SIZE + block_row
    n = col * BLOCK_SIZE + block_col
    mask = m < rows and n < cols
    x_val = tl.load(x + m * cols + n, mask=mask)
    partial_sum = tl.sum(x_val, axis=0)
    tl.store(output + row * cols + col, partial_sum, mask=mask)

def solution(x):
    rows, cols = x.shape
    output = torch.zeros((rows, cols), dtype=torch.float32, device=x.device)
    grid = lambda meta: (
        triton.cdiv(rows, meta['BLOCK_SIZE']),
        triton.cdiv(cols, meta['BLOCK_SIZE']),
    )
    ref_kernel[grid](x, output, rows, cols, BLOCK_SIZE=32)
    return output
