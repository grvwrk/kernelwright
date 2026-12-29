import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // (n_cols // BLOCK_SIZE)
    col_base = pid % (n_cols // BLOCK_SIZE) * BLOCK_SIZE
    offsets = col_base + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols
    x = tl.load(x_ptr + row * n_cols + offsets, mask=mask)
    
    # Compute max for numerical stability
    max_val = tl.max(x, axis=0)
    x -= max_val
    exp_x = tl.exp(x)
    
    # Compute sum of exps for softmax
    exp_sum = tl.sum(exp_x, axis=0)
    
    # Compute softmax
    out = exp_x / exp_sum
    tl.store(out_ptr + row * n_cols + offsets, out, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n_rows, n_cols = x.shape
    grid = (triton.cdiv(n_rows, 32),)
    softmax_kernel[grid](x, out, n_rows, n_cols, BLOCK_SIZE=32)
    return out
