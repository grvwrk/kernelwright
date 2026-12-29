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
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    row_start = block_start // cols
    col_start = block_start % cols
    num_elements = rows * cols
    num_elements_in_block = BLOCK_SIZE
    row_in_block = row_start % BLOCK_SIZE
    col_in_block = col_start % BLOCK_SIZE
    row_end = min(rows, row_start + num_elements_in_block)
    col_end = min(cols, col_start + num_elements_in_block)

    for row in range(row_in_block, row_end):
        for col in range(col_in_block, col_end):
            x_val = tl.load(x_ptr + row * cols + col, mask=col < cols)
            y_val = tl.load(y_ptr + row * cols + col, mask=col < cols)
            silu_val = x_val * (1.0 + tl.exp(-x_val))
            tl.store(output_ptr + row * cols + col, silu_val * y_val, mask=col < cols)

def solution(x, y):
    rows, cols = x.shape
    output = torch.empty_like(x)
    grid = lambda meta: (triton.cdiv(rows * cols, meta['BLOCK_SIZE']),)
    silu_kernel[grid](x, y, output, rows, cols, BLOCK_SIZE=128)
    return output
