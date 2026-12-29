import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def leaky_relu_kernel(x_ptr, y_ptr, rows, cols, stride_x, stride_y, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    row = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col = tl.arange(0, BLOCK_SIZE)
    m = row[:, None] < rows
    n = col[None, :] < cols
    coords = tl.make_range(row[m, None], col[n])
    x = tl.load(x_ptr + coords, mask=m & n)
    y = tl.where(x > 0, x, 0.01 * x)
    tl.store(y_ptr + coords, y, mask=m & n)

def solution(x):
    rows, cols = x.shape
    x_ptr = x.data_ptr()
    y = torch.empty_like(x)
    y_ptr = y.data_ptr()
    stride_x = x.stride(0)
    stride_y = y.stride(0)
    BLOCK_SIZE = 32
    grid = lambda meta: (triton.cdiv(rows, meta['BLOCK_SIZE']), triton.cdiv(cols, meta['BLOCK_SIZE']))
    leaky_relu_kernel[grid](x_ptr, y_ptr, rows, cols, stride_x, stride_y, BLOCK_SIZE)
    return y
