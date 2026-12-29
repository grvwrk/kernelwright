import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid
    col = tl.arange(0, BLOCK_SIZE)
    offsets = row * n_cols + col
    mask = offsets < n_rows * n_cols
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # Compute max for numerical stability
    max_x = tl.max(x, axis=1, mask=mask)
    max_x = tl.broadcast(max_x[:, None], x.shape)
    exp_x = tl.exp(x - max_x)
    sum_exp_x = tl.sum(exp_x, axis=1, mask=mask)
    sum_exp_x = tl.broadcast(sum_exp_x[:, None], x.shape)
    softmax = exp_x / sum_exp_x
    
    tl.store(out_ptr + offsets, softmax, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n_rows, n_cols = x.shape
    grid = (triton.cdiv(n_rows, 1024),)
    softmax_kernel[grid](x, out, n_rows, n_cols, BLOCK_SIZE=1024)
    return out
