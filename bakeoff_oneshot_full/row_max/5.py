import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def max_kernel(x_ptr, out_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // (BLOCK_SIZE // cols)
    col_start = pid % (BLOCK_SIZE // cols) * cols
    row_offsets = row * cols + tl.arange(0, cols)
    col_mask = row_offsets < cols
    max_val = tl.load(x_ptr + row_offsets, mask=col_mask)
    max_val = tl.max(max_val)
    tl.store(out_ptr + row, max_val)

def solution(x):
    x = x.contiguous()
    out = torch.empty((x.shape[0],), dtype=torch.float32, device=x.device)
    n_rows, n_cols = x.shape
    grid = (triton.cdiv(n_rows, BLOCK_SIZE),)
    max_kernel[grid](x, out, n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE)
    return out
