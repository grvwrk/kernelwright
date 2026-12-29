import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def log_softmax_kernel(x_ptr, output_ptr, rows, cols, row_stride, col_stride, max_val, BLOCK_SIZE: tl.constexpr):
    row_id = tl.program_id(0)
    col_id = tl.program_id(1)
    row_offset = row_id * row_stride
    col_offset = col_id * col_stride
    x = tl.load(x_ptr + row_offset + col_offset)
    x_max = tl.max(x, axis=1)
    exp_x = tl.exp(x - x_max)
    exp_sum = tl.sum(exp_x, axis=1)
    log_sum = tl.log(exp_sum)
    output = x - x_max - log_sum
    tl.store(output_ptr + row_offset + col_offset, output)

def solution(x):
    rows, cols = x.shape
    x = x.contiguous().cuda()
    output = torch.empty_like(x)
    max_val = x.max()
    grid = (triton.cdiv(rows, BLOCK_SIZE), triton.cdiv(cols, BLOCK_SIZE))
    log_softmax_kernel[grid](x, output, rows, cols, x.stride(0), x.stride(1), max_val, BLOCK_SIZE)
    return output
