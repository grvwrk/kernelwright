import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def mean_kernel(x_ptr, out_ptr, rows, cols, stride, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    x = x_ptr + row * stride + col
    col_offsets = tl.arange(0, BLOCK_SIZE)
    x = x + col_offsets
    x = tl.load(x, mask=col_offsets < cols)
    mean = tl.sum(x, axis=1) / cols
    tl.store(out_ptr + row, mean)

def solution(x):
    rows, cols = x.shape
    BLOCK_SIZE = 32
    grid = (triton.cdiv(rows, BLOCK_SIZE), triton.cdiv(cols, BLOCK_SIZE))
    mean = torch.zeros(rows, dtype=torch.float32, device=x.device)
    mean_kernel[grid, (BLOCK_SIZE, BLOCK_SIZE)](x, mean, rows, cols, x.stride(0), BLOCK_SIZE)
    return mean
