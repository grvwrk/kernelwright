import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def leaky_relu_kernel(
    x_ptr, y_ptr,
    rows, cols, stride_x, stride_y,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    row = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col = tl.arange(0, BLOCK_SIZE)
    mask = row < rows
    x = tl.load(x_ptr + row * stride_x + col, mask=mask)
    y = tl.where(x > 0, x, 0.01 * x)
    tl.store(y_ptr + row * stride_y + col, y, mask=mask)

def solution(x):
    rows, cols = x.shape
    x = x.contiguous()
    y = torch.empty_like(x)
    grid = lambda meta: (triton.cdiv(rows, meta['BLOCK_SIZE']), 1)
    leaky_relu_kernel[grid, (triton.next_power_of_2(cols), 1, 1)](
        x, y,
        rows, cols, x.stride(0), y.stride(0),
        BLOCK_SIZE=32
    )
    return y
