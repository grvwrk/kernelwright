import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def sum_last_dim_kernel(x_ptr, out_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // (cols // BLOCK_SIZE)
    col_start = (pid % (cols // BLOCK_SIZE)) * BLOCK_SIZE
    col_end = min(col_start + BLOCK_SIZE, cols)
    offsets = row * cols + tl.arange(col_start, col_end)
    x = tl.load(x_ptr + offsets)
    tl.store(out_ptr + row, x.sum(axis=-1))

def solution(x):
    x = x.contiguous()
    out = torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device)
    rows, cols = x.shape[:-1], x.shape[-1]
    grid = (triton.cdiv(rows * (cols // BLOCK_SIZE), 1024),)
    sum_last_dim_kernel[grid](x, out, rows, cols, BLOCK_SIZE=1024)
    return out
