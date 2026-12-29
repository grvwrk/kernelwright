import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, rows, cols, stride_x, stride_y, stride_out, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(axis=0)
    col = tl.program_id(axis=1)
    x = tl.load(x_ptr + row * stride_x + col, mask=col < cols, other=0.0)
    y = tl.load(y_ptr + row * stride_y + col, mask=col < cols, other=0.0)
    output = x + y
    tl.store(output_ptr + row * stride_out + col, output, mask=col < cols)

def solution(x, y):
    rows, cols = x.shape
    stride_x = x.stride(0)
    stride_y = y.stride(0)
    stride_out = rows
    output = torch.zeros_like(x)
    grid = (triton.cdiv(rows, BLOCK_SIZE), triton.cdiv(cols, BLOCK_SIZE))
    add_kernel[grid](x, y, output, rows, cols, stride_x, stride_y, stride_out, BLOCK_SIZE=32)
    return output
