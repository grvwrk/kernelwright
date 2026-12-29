import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def relu_square_kernel(x_ptr, y_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    grid_size = tl.cdiv(rows * cols, BLOCK_SIZE)
    coords = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    r = coords // cols
    c = coords % cols
    x = tl.load(x_ptr + r * cols + c, mask=(r < rows) & (c < cols), boundary_check=False)
    y = tl.maximum(x, 0) ** 2
    tl.store(y_ptr + r * cols + c, y, mask=(r < rows) & (c < cols), boundary_check=False)

def solution(x):
    rows, cols = x.shape
    x = x.contiguous()
    y = torch.empty_like(x)
    BLOCK_SIZE = 128
    grid_size = (rows * cols + BLOCK_SIZE - 1) // BLOCK_SIZE
    relu_square_kernel[grid_size, BLOCK_SIZE](x, y, rows, cols, BLOCK_SIZE)
    return y
