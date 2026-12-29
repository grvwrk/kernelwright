import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def clamp_kernel(x_ptr, x_shape, x_stride, y_ptr, y_shape, y_stride, BLOCK_SIZE: tl.constexpr):
    x_idx = tl.program_id(0)
    x_offset = x_idx * BLOCK_SIZE
    x_end = min(x_offset + BLOCK_SIZE, x_shape[0])
    for i in range(x_offset, x_end):
        x_val = tl.load(x_ptr + i * x_stride)
        y_val = tl.max(tl.min(x_val, 1.0), -1.0)
        tl.store(y_ptr + i * y_stride, y_val)

def solution(x):
    rows, cols = x.shape
    x_strides = x.stride(0)
    y = torch.empty_like(x)
    y_strides = y.stride(0)
    BLOCK_SIZE = 256
    grid = triton.cdiv(rows, BLOCK_SIZE)
    clamp_kernel[grid, BLOCK_SIZE](x.data_ptr(), torch.tensor(rows).to('cuda'), torch.tensor(x_strides).to('cuda'),
                                  y.data_ptr(), torch.tensor(rows).to('cuda'), torch.tensor(y_strides).to('cuda'), BLOCK_SIZE)
    return y
