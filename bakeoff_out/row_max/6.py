import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def max_kernel(
    x, x_max, rows, cols, col_stride, x_max_ptr, ROW_BLOCK_SIZE: tl.constexpr, COL_BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    row = pid * ROW_BLOCK_SIZE + tl.arange(0, ROW_BLOCK_SIZE)
    col = pid * COL_BLOCK_SIZE + tl.arange(0, COL_BLOCK_SIZE)
    x_ptrs = x + row[:, None] * col_stride + col[None, :]
    x_maxs = x_ptrs.to(tl.float32)
    tl.max_sync(x_maxs, ROW_BLOCK_SIZE * COL_BLOCK_SIZE)
    x_max[row, col] = x_maxs

@triton.jit
def max_sync_kernel(
    x_max, rows, cols, ROW_BLOCK_SIZE: tl.constexpr, COL_BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    row = pid * ROW_BLOCK_SIZE + tl.arange(0, ROW_BLOCK_SIZE)
    col = pid * COL_BLOCK_SIZE + tl.arange(0, COL_BLOCK_SIZE)
    x_max_ptrs = x_max + row[:, None] * cols + col[None, :]
    tl.max_sync(x_max_ptrs, ROW_BLOCK_SIZE * COL_BLOCK_SIZE)

def solution(x):
    rows, cols = x.shape
    x_max = torch.zeros((rows, 1), dtype=torch.float32, device=x.device)
    grid = lambda meta: (triton.cdiv(rows, meta['ROW_BLOCK_SIZE']), 1)
    max_kernel[grid](x, x_max, rows, cols, cols, tl.tensor(x_max_ptr, dtype=torch.int32), ROW_BLOCK_SIZE=32, COL_BLOCK_SIZE=1)
    grid = lambda meta: (triton.cdiv(rows, meta['ROW_BLOCK_SIZE']), 1)
    max_sync_kernel[grid](x_max, rows, cols, ROW_BLOCK_SIZE=32, COL_BLOCK_SIZE=1)
    return x_max
