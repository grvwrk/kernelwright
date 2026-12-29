import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    col = pid % n_cols
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_rows
    x = tl.load(x_ptr + offsets * n_cols + col, mask=mask)
    exp_x = tl.exp(x)
    sum_exp_x = tl.sum(exp_x, axis=0)
    out = exp_x / sum_exp_x
    tl.store(out_ptr + offsets * n_cols + col, out, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n_rows, n_cols = x.shape
    grid = (triton.cdiv(n_rows, 1024) * n_cols,)
    softmax_kernel[grid](x, out, n_rows, n_cols, BLOCK_SIZE=1024)
    return out
