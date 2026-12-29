import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def relu_kernel(
    x_ptr, y_ptr,
    rows, cols,
    BLOCK_SIZE_X: tl.constexpr, BLOCK_SIZE_Y: tl.constexpr
):
    x_idx = tl.program_id(axis=0) * BLOCK_SIZE_X + tl.pid_x()
    y_idx = tl.program_id(axis=1) * BLOCK_SIZE_Y + tl.pid_y()
    x_local = tl.load(x_ptr + x_idx * cols + y_idx, mask=(x_idx < rows) & (y_idx < cols))
    y_local = tl.max(x_local, 0.0)
    tl.store(y_ptr + x_idx * cols + y_idx, y_local, mask=(x_idx < rows) & (y_idx < cols))

def solution(x):
    rows, cols = x.shape
    output = torch.empty_like(x)
    grid = (triton.cdiv(rows, 32), triton.cdiv(cols, 32))
    relu_kernel[grid](x, output, rows, cols, 32, 32)
    return output
