import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def sum_kernel(
    x_ptr, output_ptr,
    rows, cols,
    BLOCK_SIZE: tl.constexpr
):
    row_id = tl.program_id(0)
    col_id = tl.program_id(1)
    row_offset = row_id * cols
    col_offset = col_id * BLOCK_SIZE
    x = x_ptr[row_offset + col_offset : row_offset + col_offset + BLOCK_SIZE]
    output = tl.sum(x, axis=0)
    output_ptr[row_id] = output

def solution(x):
    rows, cols = x.shape
    output = torch.zeros(rows, dtype=torch.float32, device=x.device)
    BLOCK_SIZE = 1024
    num_blocks_row = (rows + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_blocks_col = (cols + BLOCK_SIZE - 1) // BLOCK_SIZE
    grid = (num_blocks_row, num_blocks_col)
    sum_kernel[grid](x, output, rows, cols, BLOCK_SIZE)
    return output
