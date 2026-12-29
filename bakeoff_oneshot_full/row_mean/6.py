import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def mean_kernel(x_ptr, out_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // cols
    col = pid % cols
    row_base = row * cols
    offsets = row_base + col + tl.arange(0, BLOCK_SIZE)
    mask = offsets < row_base + cols
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(out_ptr + row, tl.sum(x, axis=0) / cols, mask=tl.all(mask))

def solution(x):
    x = x.contiguous()
    out = torch.empty((x.shape[0],), dtype=torch.float32, device=x.device)
    grid = (x.shape[0],)
    mean_kernel[grid](x, out, x.shape[0], x.shape[1], BLOCK_SIZE=1024)
    return out
