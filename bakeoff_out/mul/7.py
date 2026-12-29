import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def multiply_kernel(
    x_ptr, y_ptr, output_ptr,
    rows, cols, stride_x, stride_y, stride_out,
    BLOCK_SIZE: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    x_coord = row * stride_x + col
    y_coord = row * stride_y + col
    if row < rows and col < cols:
        output_ptr[x_coord] = x_ptr[x_coord] * y_ptr[y_coord]

def solution(x, y):
    assert x.shape == y.shape, "Input tensors must have the same shape"
    rows, cols = x.shape
    x_ptr = x.contiguous().cuda().data_ptr()
    y_ptr = y.contiguous().cuda().data_ptr()
    output_ptr = torch.empty_like(x).cuda().data_ptr()
    stride_x = x.stride(0)
    stride_y = y.stride(0)
    stride_out = output_ptr.stride(0)
    BLOCK_SIZE = 32
    grid = (tl.cdiv(rows, BLOCK_SIZE), tl.cdiv(cols, BLOCK_SIZE))
    multiply_kernel[grid](x_ptr, y_ptr, output_ptr, rows, cols, stride_x, stride_y, stride_out, BLOCK_SIZE)
    return torch.from_ptr(output_ptr, x.shape, dtype=torch.float32)
