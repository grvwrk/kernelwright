import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(x_ptr, out_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // cols
    col = pid % cols
    offsets = row * cols + col
    x = tl.load(x_ptr + offsets)
    max_val = tl.max(x)
    exp_x = tl.exp(x - max_val)
    sum_exp_x = tl.zeros_like(exp_x)
    for _ in range(8):  # Assume 8 is enough for numerical stability
        sum_exp_x += exp_x
    out = exp_x / sum_exp_x
    tl.store(out_ptr + offsets, out)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n_rows, n_cols = x.shape
    grid = (triton.cdiv(n_rows * n_cols, 1024),)
    softmax_kernel[grid](x, out, n_rows, n_cols, BLOCK_SIZE=1024)
    return out
