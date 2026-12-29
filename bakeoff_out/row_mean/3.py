import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def mean_kernel(x_ptr, output_ptr, rows, cols, block_size: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    row_start = row * cols
    col_start = col * block_size
    col_end = min(col_start + block_size, cols)
    col_range = col_end - col_start
    accum = tl.zeros((block_size,), tl.float32)
    for col_idx in range(col_start, col_end):
        accum += tl.load(x_ptr + row_start + col_idx)
    tl.store(output_ptr + row, accum / col_range)

def solution(x):
    rows, cols = x.shape
    output = torch.zeros((rows,), dtype=torch.float32, device=x.device)
    block_size = 128
    grid = (triton.cdiv(rows, block_size), triton.cdiv(cols, block_size))
    mean_kernel[grid](x, output, rows, cols, block_size=block_size)
    return output
