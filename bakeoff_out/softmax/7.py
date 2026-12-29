import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(
    x_ptr, output_ptr, rows, cols, row_stride, col_stride, BLOCK_SIZE=256
):
    pid = tl.program_id(axis=0)
    block_start_row = pid * BLOCK_SIZE
    block_start_col = pid * BLOCK_SIZE
    m = block_start_row + tl.arange(0, BLOCK_SIZE)
    n = block_start_col + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + m[:, None] * row_stride + n[None, :], mask=m < rows and n < cols)
    max_val = tl.max(x)
    exp_x = tl.exp(x - max_val)
    sum_exp_x = tl.sum(exp_x, axis=1)
    output = exp_x / sum_exp_x[:, None]
    tl.store(output_ptr + m[:, None] * row_stride + n[None, :], output, mask=m < rows and n < cols)

def solution(x):
    rows, cols = x.shape
    x_ptr = x.data_ptr()
    output_ptr = torch.empty_like(x).data_ptr()
    grid = lambda meta: (triton.cdiv(rows, meta['BLOCK_SIZE']), triton.cdiv(cols, meta['BLOCK_SIZE']))
    softmax_kernel[grid](x_ptr, output_ptr, rows, cols, x.stride(0), x.stride(1))
    return torch.tensor(output_ptr).reshape(rows, cols)
