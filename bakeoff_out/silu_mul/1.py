import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def silu_and_mul_kernel(
    x_ptr, y_ptr, output_ptr,
    rows, cols, stride_x, stride_y, stride_out,
    BLOCK_SIZE=32
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    x_idx = row * stride_x + col
    y_idx = row * stride_y + col
    output_idx = row * stride_out + col

    x = tl.load(x_ptr + x_idx)
    y = tl.load(y_ptr + y_idx)
    silu_x = x * (x >= 0) + (tl.exp(x) - 1) / (tl.exp(x) + 1) * (x < 0)
    output = silu_x * y
    tl.store(output_ptr + output_idx, output)

def solution(x, y):
    rows, cols = x.shape
    x_ptr = x.data_ptr()
    y_ptr = y.data_ptr()
    output = torch.zeros_like(x)
    output_ptr = output.data_ptr()

    grid = (triton.cdiv(rows, BLOCK_SIZE), triton.cdiv(cols, BLOCK_SIZE))
    silu_and_mul_kernel[grid](x_ptr, y_ptr, output_ptr, rows, cols, x.stride(0), y.stride(0), output.stride(0))
    return output
