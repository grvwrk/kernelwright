import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(x_ptr, out_ptr, n_rows, n_cols, stride_row, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    offsets = row * stride_row + col
    x = tl.load(x_ptr + offsets)
    max_x = tl.max(x)
    exp_x = tl.exp(x - max_x)
    sum_exp_x = tl.sum(exp_x)
    out = exp_x / sum_exp_x
    tl.store(out_ptr + offsets, out)

def solution(x):
    x = x.contiguous()
    n_rows, n_cols = x.shape
    out = torch.empty_like(x)
    BLOCK_SIZE_X = triton.next_power_of_2(n_cols)
    BLOCK_SIZE_Y = 1
    softmax_kernel[(n_rows, n_cols)](x, out, n_rows, n_cols, x.stride(0), BLOCK_SIZE_X=BLOCK_SIZE_X, BLOCK_SIZE_Y=BLOCK_SIZE_Y)
    return out
