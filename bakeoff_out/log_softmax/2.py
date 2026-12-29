import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def log_softmax_kernel(x_ptr, output_ptr, rows, cols, row_stride, col_stride, BLOCK_SIZE: tl.constexpr):
    x_idx = tl.program_id(axis=0)
    row_off = x_idx * row_stride
    x = tl.load(x_ptr + row_off, mask=tl.arange(rows) < rows)
    log_max = tl.max(x)
    exp_x = tl.exp(x - log_max)
    sum_exp = tl.sum(exp_x)
    log_sum_exp = tl.log(sum_exp)
    output = x - log_max - log_sum_exp
    tl.store(output_ptr + row_off, output, mask=tl.arange(rows) < rows)

def solution(x):
    rows, cols = x.shape
    row_stride = cols
    col_stride = 1
    output = torch.empty_like(x)
    grid = (triton.cdiv(rows, BLOCK_SIZE), 1)
    log_softmax_kernel[grid](x, output, rows, cols, row_stride, col_stride, BLOCK_SIZE=32)
    return output
