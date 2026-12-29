import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // n_cols
    col = pid % n_cols
    offsets = row * n_cols + col
    x = tl.load(x_ptr + offsets)
    
    # Softmax computation
    max_val = tl.max(x)
    exp_x = tl.exp(x - max_val)
    sum_exp_x = tl.sum(exp_x)
    out = exp_x / sum_exp_x
    
    tl.store(out_ptr + offsets, out)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n_rows, n_cols = x.shape
    grid = (triton.cdiv(n_rows * n_cols, 1024),)
    softmax_kernel[grid](x, out, n_rows, n_cols, BLOCK_SIZE=1024)
    return out
