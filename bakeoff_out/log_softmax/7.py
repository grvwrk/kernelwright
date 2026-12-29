import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(
    x_ptr, x_mask, output_ptr, rows, cols, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    row_start = pid * BLOCK_SIZE
    row_end = min(row_start + BLOCK_SIZE, rows)
    col_start = pid * BLOCK_SIZE
    col_end = min(col_start + BLOCK_SIZE, cols)

    for row in range(row_start, row_end):
        max_val = -float('inf')
        for col in range(cols):
            val = tl.load(x_ptr + row * cols + col, mask=tl.is_valid(col, cols))
            max_val = tl.maximum(max_val, val)

        for col in range(col_start, col_end):
            val = tl.load(x_ptr + row * cols + col, mask=tl.is_valid(col, cols))
            exp_val = tl.exp(val - max_val)
            tl.store(output_ptr + row * cols + col, exp_val, mask=tl.is_valid(col, cols))

    sum_ptr = tl.zeros blockDim.x, dtype=tl.float32)
    for col in range(col_start, col_end):
        exp_val = tl.load(output_ptr + row * cols + col, mask=tl.is_valid(col, cols))
        sum_ptr[0] += exp_val

    tl.copysig(sum_ptr, output_ptr)

def solution(x):
    rows, cols = x.shape
    output = torch.zeros_like(x)
    BLOCK_SIZE = 32
    grid = ((rows + BLOCK_SIZE - 1) // BLOCK_SIZE, (cols + BLOCK_SIZE - 1) // BLOCK_SIZE)
    ref_kernel[grid](x, x_mask=None, output_ptr=output, rows=rows, cols=cols, BLOCK_SIZE=BLOCK_SIZE)
    sum_ptr = torch.zeros(1, device=x.device, dtype=torch.float32)
    tl.copysig(sum_ptr, output_ptr=output)
    output = torch.log(output) - torch.log(sum_ptr)
    return output
