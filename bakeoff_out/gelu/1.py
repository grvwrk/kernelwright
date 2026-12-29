import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_kernel(
    x_ptr, output_ptr,
    rows, cols,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    grid = tl.program_id(axis=1)
    row = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col = grid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row_mask = row[:, None] < rows
    col_mask = col[None, :] < cols
    mask = row_mask & col_mask
    x = tl.load(x_ptr + row[:, None] * cols + col[None, :], mask=mask, boundary_check=True)
    f = 0.5 * (1.0 + tl.erf(x / tl.sqrt(2.0)))
    tl.store(output_ptr + row[:, None] * cols + col[None, :], f, mask=mask)

def solution(x):
    rows, cols = x.shape
    output = torch.empty_like(x)
    grid = (rows + 31) // 32, (cols + 31) // 32
    block = (32, 32)
    gelu_kernel[grid, block](x, output, rows, cols)
    return output
