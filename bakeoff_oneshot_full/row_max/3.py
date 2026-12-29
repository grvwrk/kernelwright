import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def max_kernel(x_ptr, out_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // (cols // BLOCK_SIZE)
    col_base = pid % (cols // BLOCK_SIZE) * BLOCK_SIZE
    offsets = row * cols + col_base + tl.arange(0, BLOCK_SIZE)
    mask = offsets < row * cols + cols
    x = tl.load(x_ptr + offsets, mask=mask)
    x_max = tl.max(x, mask=mask)
    tl.store(out_ptr + row, x_max)

def solution(x):
    x = x.contiguous()
    out = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
    grid = (x.shape[0],)
    max_kernel[grid](x, out, x.shape[0], x.shape[1], BLOCK_SIZE=1024)
    return out
