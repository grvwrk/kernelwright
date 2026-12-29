import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def mean_kernel(x_ptr, out_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // (BLOCK_SIZE // rows)
    col = pid % (BLOCK_SIZE // cols)
    row_off = row * cols
    col_off = col * rows
    offsets = row_off + col_off + tl.arange(0, rows * cols)
    mask = offsets < (rows * cols)
    x = tl.load(x_ptr + offsets, mask=mask)
    mean = tl.sum(x, axis=0, mask=mask) / rows
    tl.store(out_ptr + col, mean, mask=col < cols)

def solution(x):
    x = x.contiguous()
    out = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
    rows = x.shape[1]
    cols = x.shape[0]
    grid = (triton.cdiv(rows * cols, 1024),)
    mean_kernel[grid](x, out, rows, cols, BLOCK_SIZE=1024)
    return out
