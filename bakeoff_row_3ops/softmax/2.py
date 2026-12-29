import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(x_ptr, out_ptr, n_elements, n_rows, n_cols, stride_col, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // BLOCK_SIZE
    col_offset = pid % BLOCK_SIZE
    offsets = col_offset + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols
    x = tl.load(x_ptr + row * stride_col + offsets, mask=mask)
    max_val = tl.max(x, axis=0)
    exp_x = tl.exp(x - max_val)
    sum_exp_x = tl.sum(exp_x, axis=0)
    out = exp_x / sum_exp_x
    tl.store(out_ptr + row * stride_col + offsets, out, mask=mask)

def solution(x):
    x = x.contiguous()
    n_rows, n_cols = x.shape
    out = torch.empty_like(x)
    stride_col = x.stride(1)
    BLOCK_SIZE = min(n_cols, triton.next_power_of_2(1024))
    grid = (triton.cdiv(n_rows, BLOCK_SIZE),)
    softmax_kernel[grid](x, out, n_rows * n_cols, n_rows, n_cols, stride_col, BLOCK_SIZE=BLOCK_SIZE)
    return out
