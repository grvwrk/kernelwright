import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def clamp_kernel(
    x_ptr, x_shape, x_strides, y_ptr, y_shape, y_strides,
    rows, cols, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    row = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col = tl.arange(0, BLOCK_SIZE)
    mask = row[:, None] < rows[0] and col < cols[0]
    x_index = row * x_strides[0] + col * x_strides[1]
    x_value = tl.load(x_ptr + x_index, mask=mask)
    y_value = tl.max(tl.min(x_value, 1.0), -1.0)
    y_index = row * y_strides[0] + col * y_strides[1]
    tl.store(y_ptr + y_index, y_value, mask=mask)

def solution(x):
    rows, cols = x.shape
    BLOCK_SIZE = 32
    grid = ((rows + BLOCK_SIZE - 1) // BLOCK_SIZE, (cols + BLOCK_SIZE - 1) // BLOCK_SIZE)
    y = torch.empty_like(x)
    clamp_kernel[grid](x, x.shape, x.stride, y, y.shape, y.stride, rows, cols, BLOCK_SIZE)
    return y
