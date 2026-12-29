import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(
    x_ptr, y_ptr, out_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    x = tl.load(x_ptr + row * n_cols + col)
    y = tl.load(y_ptr + row * n_cols + col)
    out = x * y
    tl.store(out_ptr + row * n_cols + col, out)

def solution(x, y):
    assert x.is_cuda and y.is_cuda and x.dtype == torch.float32 and y.dtype == torch.float32
    rows, cols = x.shape
    output = torch.zeros_like(x)
    block_size = 32
    grid = (triton.cdiv(rows, block_size), triton.cdiv(cols, block_size))
    ref_kernel[grid](x, y, output, rows, cols, block_size)
    return output
