import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def sum_last_dim_kernel(x_ptr, out_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // (BLOCK_SIZE // rows)
    col_start = pid % (BLOCK_SIZE // rows) * cols
    offsets = row * cols + tl.arange(0, cols)
    mask = offsets < (row + 1) * cols
    x = tl.load(x_ptr + offsets, mask=mask)
    sums = tl.sum(x, axis=0, keepdims=False)
    tl.store(out_ptr + row, sums)

def solution(x):
    x = x.contiguous()
    out = torch.empty((x.shape[0],), dtype=torch.float32, device=x.device)
    grid = (triton.cdiv(x.shape[0], 1024),)
    sum_last_dim_kernel[grid](x, out, x.shape[0], x.shape[1], BLOCK_SIZE=1024)
    return out
