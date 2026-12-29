import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def max_kernel(x_ptr, out_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // cols
    col_start = pid % cols
    offsets = row * cols + col_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < rows * cols
    x = tl.load(x_ptr + offsets, mask=mask)
    max_vals = tl.max(x, axis=0, mask=mask)
    tl.store(out_ptr + row * cols + col_start, max_vals, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty((x.shape[0],), dtype=torch.float32, device=x.device)
    n_rows, n_cols = x.shape
    grid = (triton.cdiv(n_rows, 32), n_cols)
    max_kernel[grid](x, out, n_rows, n_cols, BLOCK_SIZE=32)
    return out
