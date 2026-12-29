import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def sum_kernel(x_ptr, out_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // (cols // BLOCK_SIZE)
    col_start = pid % (cols // BLOCK_SIZE) * BLOCK_SIZE
    row_offset = row * cols
    col_mask = col_start + tl.arange(0, BLOCK_SIZE) < cols
    x = tl.load(x_ptr + row_offset + col_start, mask=col_mask)
    col_sum = tl.sum(x, axis=0)
    tl.store(out_ptr + row, col_sum)

def solution(x):
    x = x.contiguous()
    out = torch.empty(x.size(0), dtype=torch.float32, device=x.device)
    grid = (triton.cdiv(x.size(0), 32),)
    sum_kernel[grid](x, out, x.size(0), x.size(1), BLOCK_SIZE=32)
    return out
