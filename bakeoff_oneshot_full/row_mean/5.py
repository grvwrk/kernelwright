import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def mean_kernel(x_ptr, out_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // (BLOCK_SIZE // cols)
    col_start = pid % (BLOCK_SIZE // cols) * cols
    row_offset = row * cols
    col_mask = col_start + tl.arange(0, cols) < cols
    x = tl.load(x_ptr + row_offset + col_start, mask=col_mask)
    tl.store(out_ptr + row, tl.sum(x, axis=0) / cols)

def solution(x):
    x = x.contiguous()
    out = torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device)
    n_rows, n_cols = x.shape[:-1]
    grid = (triton.cdiv(n_rows, BLOCK_SIZE),)
    mean_kernel[grid](x, out, n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE)
    return out
