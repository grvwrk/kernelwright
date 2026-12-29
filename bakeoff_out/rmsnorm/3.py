import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def kernel(x_ptr, x_shape, x_strides, y_ptr, y_shape, y_strides, block_size: tl.constexpr):
    pid = tl.program_id(0)
    grid_size = tl.cdiv(x_shape[0], block_size)
    row = pid
    if row >= grid_size:
        return
    col_start = tl.arange(0, x_shape[1], block_size)
    col_end = tl.arange(block_size, x_shape[1] + 1, block_size)
    row_start = row * x_shape[1]
    row_end = (row + 1) * x_shape[1]
    block_size_x = col_end - col_start
    block_size_y = row_end - row_start
    x_block_ptr = x_ptr + row_start * x_strides[0] + col_start[0] * x_strides[1]
    y_block_ptr = y_ptr + row_start * y_strides[0] + col_start[0] * y_strides[1]
    sum_block = tl.zeros((block_size_y, block_size_x), dtype=tl.float32)
    for col in range(block_size_x):
        x_val = tl.load(x_block_ptr + col * x_strides[1])
        sum_block[:, col] = tl.math.fma(x_val, x_val, sum_block[:, col])
    sum_block = tl.math.reduce(sum_block, tl.arange(block_size_y), tl.sum, dtype=tl.float32)
    mean = sum_block / block_size_y
    rsqrt = tl.math.rsqrt(mean + 1e-6)
    for col in range(block_size_x):
        x_val = tl.load(x_block_ptr + col * x_strides[1])
        y_val = x_val * rsqrt
        tl.store(y_block_ptr + col * y_strides[1], y_val)

def solution(x):
    rows, cols = x.shape
    x_ptr = x.data_ptr()
    y_ptr = torch.empty_like(x).data_ptr()
    x_shape = x.shape
    x_strides = x.stride()
    y_shape = y_shape = x_shape
    y_strides = y_stride = x_strides
    block_size = 64
    grid_size = tl.cdiv(rows, block_size)
    grid_size = (grid_size, 1)
    block_size = (block_size, 1)
    kernel[grid_size, block_size](x_ptr, x_shape, x_strides, y_ptr, y_shape, y_strides, block_size)
    return torch.from_numpy(y_ptr).reshape(rows, cols)
