import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // (n_cols // BLOCK_SIZE)
    col = pid % (n_cols // BLOCK_SIZE)
    offsets = row * n_cols + col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_rows * n_cols
    x = tl.load(x_ptr + offsets, mask=mask)
    max_val = tl.max(x, axis=0, mask=mask)
    tl.store(out_ptr + offsets, x - max_val, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n_rows, n_cols = x.shape
    grid = (triton.cdiv(n_rows * n_cols, 1024),)
    ref_kernel[grid](x, out, n_rows, n_cols, BLOCK_SIZE=1024)
    return out
