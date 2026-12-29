import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(
    x_ptr, y_ptr, out_ptr,
    rows: tl.int32, cols: tl.int32,
    stride_x: tl.int32, stride_y: tl.int32, stride_out: tl.int32,
    BLOCK_SIZE: tl.constexpr
):
    row = tl.program_id(axis=0)
    col = tl.program_id(axis=1)
    if row >= rows or col >= cols:
        return
    x_idx = row * stride_x + col
    y_idx = row * stride_y + col
    out_idx = row * stride_out + col
    out_ptr[out_idx] = x_ptr[x_idx] + y_ptr[y_idx]

def solution(x, y):
    rows, cols = x.shape
    # Compute the strides
    stride_x = x.stride(0)
    stride_y = y.stride(0)
    stride_out = rows  # Assuming the output tensor has the same shape as input tensors

    # Allocate output tensor
    out = torch.zeros_like(x)

    # Configure the grid and block size
    grid = (tl.cdiv(rows, BLOCK_SIZE), tl.cdiv(cols, BLOCK_SIZE))
    block = (BLOCK_SIZE, BLOCK_SIZE, 1)

    # Launch the kernel
    ref_kernel[grid, block](x.data_ptr(), y.data_ptr(), out.data_ptr(), rows, cols, stride_x, stride_y, stride_out, BLOCK_SIZE=BLOCK_SIZE)

    return out
