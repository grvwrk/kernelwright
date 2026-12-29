import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def leaky_relu_kernel(x_ptr, y_ptr, rows, cols, stride_x, stride_y, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    grid_size = tl.cdiv(rows * cols, BLOCK_SIZE)
    row = pid // grid_size
    col = pid % grid_size
    x_idx = row * stride_x + col
    x = tl.load(x_ptr + x_idx, mask=row < rows)
    y = tl.max(x, tl.where(x < 0, x * 0.01, x))
    y_idx = row * stride_y + col
    tl.store(y_ptr + y_idx, y, mask=row < rows)

def solution(x):
    rows, cols = x.shape
    y = torch.zeros_like(x)
    block_size = 128
    grid_size = (rows * cols + block_size - 1) // block_size
    leaky_relu_kernel[grid_size, block_size](x.data_ptr(), y.data_ptr(), rows, cols, x.stride(0), y.stride(0), block_size)
    return y
