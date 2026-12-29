import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def _ref_kernel(
    x_ptr, output_ptr, rows, cols, x_max_ptr, row_stride, output_row_stride, x_max_row_stride, num_warps=1
):
    row = tl.program_id(0)
    col = tl.program_id(1)

    x_row_base = row * row_stride
    output_row_base = row * output_row_stride
    x_max_row_base = row * x_max_row_stride

    x = tl.load(x_ptr + x_row_base + col, mask=col < cols)
    x_max = tl.load(x_max_ptr + x_max_row_base, mask=col < cols)

    output = x - x_max
    tl.store(output_ptr + output_row_base + col, output, mask=col < cols)

@triton.jit
def _find_max_kernel(
    x_ptr, x_max_ptr, rows, cols, row_stride, x_max_row_stride, num_warps=1
):
    row = tl.program_id(0)

    x_row_base = row * row_stride
    x_max_row_base = row * x_max_row_stride

    x_max = -torch.inf
    for col in range(cols):
        x = tl.load(x_ptr + x_row_base + col, mask=col < cols)
        x_max = tl.maximum(x_max, x)
    tl.store(x_max_ptr + x_max_row_base, x_max, mask=True)

def solution(x):
    rows, cols = x.shape
    x_ptr = x.data_ptr()
    output = torch.zeros_like(x, device=x.device)
    output_ptr = output.data_ptr()
    x_max = torch.zeros(rows, device=x.device)
    x_max_ptr = x_max.data_ptr()

    max_grid_size = lambda meta: (
        tl.cdiv(rows, meta['block'][0]),
        1,
    )
    max_block_size = (256, 1, 1)
    _find_max_kernel[grid=max_grid_size, block=max_block_size](
        x_ptr, x_max_ptr, rows, cols, x.stride(0), x_max.stride(0)
    )

    grid_size = lambda meta: (
        tl.cdiv(rows, meta['block'][0]),
        tl.cdiv(cols, meta['block'][1]),
    )
    block_size = (32, 32, 1)
    _ref_kernel[grid=grid_size, block=block_size, num_warps=num_warps](
        x_ptr, output_ptr, rows, cols, x_max_ptr, x.stride(0), output.stride(0), x_max.stride(0)
    )

    return output
