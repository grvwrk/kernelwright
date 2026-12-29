import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(x_ptr, out_ptr, rows, cols, BLOCK_SIZE_X: tl.constexpr, BLOCK_SIZE_Y: tl.constexpr):
    pid = tl.program_id(axis=0)
    pid_y = tl.program_id(axis=1)
    grid_size_y = tl.cdiv(cols, BLOCK_SIZE_Y)
    row_start = pid * BLOCK_SIZE_X
    col_start = pid_y * BLOCK_SIZE_Y
    offsets = pid_y * BLOCK_SIZE_Y + tl.arange(0, BLOCK_SIZE_Y)
    mask = offsets < cols
    x = tl.load(x_ptr + row_start * cols + offsets, mask=mask).to(tl.float32)
    max_x = tl.max(x, axis=0)
    x -= max_x
    exp_x = tl.exp(x)
    exp_sum = tl.sum(exp_x, axis=0)
    out = exp_x / exp_sum
    tl.store(out_ptr + row_start * cols + offsets, out, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    rows, cols = x.shape
    grid_size_x = tl.cdiv(rows, BLOCK_SIZE_X)
    grid_size_y = tl.cdiv(cols, BLOCK_SIZE_Y)
    grid = (grid_size_x, grid_size_y)
    softmax_kernel[grid](x, out, rows, cols, BLOCK_SIZE_X=BLOCK_SIZE_X, BLOCK_SIZE_Y=BLOCK_SIZE_Y)
    return out
