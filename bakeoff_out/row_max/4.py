import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def max_kernel(
    x, maxes, rows, cols, row_stride, col_stride, BLOCK_SIZE: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    x_ptr = x + row * row_stride + col * col_stride
    row_max = tl.max(x_ptr, BLOCK_SIZE)
    row_max = tl.max(row_max, 1)
    tl.store(maxes + row * row_stride, row_max)

def solution(x):
    rows, cols = x.shape
    maxes = torch.zeros(rows, dtype=torch.float32, device=x.device)
    block_size = 32
    grid = (triton.cdiv(rows, block_size), triton.cdiv(cols, block_size))
    max_kernel[grid](x, maxes, rows, cols, x.stride(0), x.stride(1), block_size)
    return maxes
