import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def silu_and_mul_kernel(x_ptr, y_ptr, output_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    row = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col = tl.arange(0, BLOCK_SIZE)
    mask = row[:, None] < n_rows[pid] and col[None, :] < n_cols[pid]
    x = tl.load(x_ptr + row[:, None] * n_cols[pid] + col[None, :], mask=mask, eviction_policy='evict_last')
    y = tl.load(y_ptr + row[:, None] * n_cols[pid] + col[None, :], mask=mask, eviction_policy='evict_last')
    silu_x = x * (1.0 + tl.exp(-x))
    tl.store(output_ptr + row[:, None] * n_cols[pid] + col[None, :], silu_x * y, mask=mask)

def solution(x, y):
    x, y = x.contiguous(), y.contiguous()
    n_rows = torch.tensor([x.size(0)], device=x.device)
    n_cols = torch.tensor([x.size(1)], device=x.device)
    output = torch.empty_like(x)
    grid = lambda meta: (triton.cdiv(x.size(0), meta['BLOCK_SIZE']), 1)
    silu_and_mul_kernel[grid](x, y, output, n_rows, n_cols, BLOCK_SIZE=32)
    return output
