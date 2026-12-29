import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(
    x_ptr, x_shape, x_stride_row, x_stride_col, output_ptr, block: tl.block_info
):
    row = block.row
    col = block.col
    if row < x_shape[0] and col < x_shape[1]:
        x_value = tl.load(x_ptr + row * x_stride_row + col * x_stride_col)
        if x_value < -1.0:
            tl.store(output_ptr + row * x_stride_row + col * x_stride_col, -1.0)
        elif x_value > 1.0:
            tl.store(output_ptr + row * x_stride_row + col * x_stride_col, 1.0)
        else:
            tl.store(output_ptr + row * x_stride_row + col * x_stride_col, x_value)

def solution(x):
    rows, cols = x.shape
    x_shape = (rows, cols)
    x_stride_row = x.stride(0)
    x_stride_col = x.stride(1)

    output = torch.empty_like(x)
    output_shape = (rows, cols)
    output_stride_row = output.stride(0)
    output_stride_col = output.stride(1)

    num_warps = 4
    num_blocks_x = (cols + 31) // 32
    num_blocks_y = (rows + 31) // 32
    grid = (num_blocks_x, num_blocks_y)
    block = (32, 32, 1)

    ref_kernel[grid, block](x, x_shape, x_stride_row, x_stride_col, output, num_warps=num_warps)

    return output
