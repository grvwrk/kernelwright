import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def reduce_kernel(
    x_ptr, 
    output_ptr,
    rows, 
    cols, 
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    row_start = pid * BLOCK_SIZE
    row_end = min(row_start + BLOCK_SIZE, rows)
    output_idx = pid

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(row_start, row_end):
        acc += x_ptr[i * cols : (i + 1) * cols]

    tl.store(output_ptr + output_idx, tl.reduce_sum(acc))

def solution(x):
    rows, cols = x.shape
    output = torch.zeros((rows,), dtype=torch.float32, device=x.device)
    grid = lambda meta: (triton.cdiv(rows, meta['BLOCK_SIZE']),)
    reduce_kernel[grid](x, output, rows, cols, BLOCK_SIZE=128)
    return output
