import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(x_ptr, out_ptr, n_rows, n_cols, stride_row, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    row_offset = row * stride_row
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(x_ptr + row_offset + cols, mask=mask)
    max_val = tl.max(x, axis=0)
    exp_x = tl.exp(x - max_val)
    sum_exp_x = tl.sum(exp_x, axis=0)
    out = exp_x / sum_exp_x
    tl.store(out_ptr + row_offset + cols, out, mask=mask)

def solution(x):
    x = x.contiguous()
    n_rows, n_cols = x.shape
    out = torch.empty_like(x)
    stride_row = x.stride(0)
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    grid = (triton.cdiv(n_rows, BLOCK_SIZE),)
    softmax_kernel[grid](x, out, n_rows, n_cols, stride_row, BLOCK_SIZE=BLOCK_SIZE)
    return out
