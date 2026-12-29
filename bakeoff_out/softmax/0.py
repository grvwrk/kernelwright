import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(
    x_ptr, output_ptr, rows, cols,:block_size_rows=32, block_size_cols=32
):
    pid_r = tl.program_id(axis=0)
    pid_c = tl.program_id(axis=1)
    r = pid_r * block_size_rows
    c = pid_c * block_size_cols
    row_start = r * cols
    row_end = min((r + block_size_rows) * cols, rows * cols)
    max_val = -float("inf")
    for i in range(row_start, row_end):
        max_val = tl.max(max_val, x_ptr[i])
    tl.store(output_ptr + row_start, max_val, mask=tl.arange(row_start, row_end) < row_end)
    tl.syncthreads()
    for i in range(row_start, row_end):
        exp_x = tl.exp(x_ptr[i] - max_val)
        tl.store(output_ptr + i, exp_x, mask=tl.arange(row_start, row_end) < row_end)
    sum_exp = 0.0
    for i in range(row_start, row_end):
        sum_exp += tl.load(output_ptr + i)
    tl.syncthreads()
    for i in range(row_start, row_end):
        tl.store(output_ptr + i, tl.load(output_ptr + i) / sum_exp, mask=tl.arange(row_start, row_end) < row_end)

def solution(x):
    rows, cols = x.shape
    output = torch.empty_like(x)
    threads_per_block = (32, 32)
    blocks_per_grid = ((rows + threads_per_block[0] - 1) // threads_per_block[0],
                       (cols + threads_per_block[1] - 1) // threads_per_block[1])
    softmax_kernel[blocks_per_grid, threads_per_block](x, output, rows, cols)
    return output
