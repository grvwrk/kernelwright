import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def relu_kernel(x_ptr, x_shape, x_stride, y_ptr, y_shape, y_stride, BLOCK_SIZE: tl.constexpr):
    x_idx = tl.program_id(0)
    x_offset = x_idx * BLOCK_SIZE
    y_offset = x_offset
    x_ptr = x_ptr + x_offset * x_stride
    y_ptr = y_ptr + y_offset * y_stride
    x = tl.load(x_ptr, mask=x_offset < x_shape[0], other=-float('inf'))
    y = tl.max(x, 0.0)
    tl.store(y_ptr, y, mask=y_offset < y_shape[0])

def solution(x):
    rows, cols = x.shape
    x_ptr = x.data_ptr()
    y = torch.empty_like(x)
    y_ptr = y.data_ptr()
    x_shape = x.shape
    y_shape = y.shape
    x_stride = x.stride(0)
    y_stride = y.stride(0)
    BLOCK_SIZE = 32
    grid_size = (rows + BLOCK_SIZE - 1) // BLOCK_SIZE
    relu_kernel[grid_size, BLOCK_SIZE](x_ptr, x_shape, x_stride, y_ptr, y_shape, y_stride, BLOCK_SIZE)
    return y
