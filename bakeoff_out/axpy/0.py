import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(
    x_ptr, y_ptr, output_ptr,
    rows: tl.constexpr, cols: tl.constexpr,
    stride_x: tl.constexpr, stride_y: tl.constexpr, stride_out: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    if row < rows and col < cols:
        x_val = tl.load(x_ptr + row * stride_x + col)
        y_val = tl.load(y_ptr + row * stride_y + col)
        output = 2.0 * x_val + y_val
        tl.store(output_ptr + row * stride_out + col, output)

def solution(x, y):
    rows, cols = x.shape
    stride_x = x.stride(0)
    stride_y = y.stride(0)
    stride_out = x.stride(0)
    output = torch.zeros_like(x)
    threads_per_block = (32, 32)
    blocks_per_grid = ((rows + threads_per_block[0] - 1) // threads_per_block[0],
                       (cols + threads_per_block[1] - 1) // threads_per_block[1])
    ref_kernel[blocks_per_grid, threads_per_block](
        x.contiguous().data_ptr(), y.contiguous().data_ptr(), output.contiguous().data_ptr(),
        rows, cols, stride_x, stride_y, stride_out
    )
    return output
