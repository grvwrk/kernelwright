import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def relu_squared_kernel(
    x_ptr, y_ptr,
    n_rows, n_cols,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    coords = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    coords = coords[:n_cols]
    x = tl.load(x_ptr + coords + pid * n_cols * 4)
    y = tl.relu(x) ** 2
    tl.store(y_ptr + coords + pid * n_cols * 4, y)

def solution(x):
    rows, cols = x.shape
    dtype = x.dtype
    y = torch.empty_like(x)
    BLOCK_SIZE = 32
    grid = (triton.cdiv(rows, BLOCK_SIZE), triton.cdiv(cols, BLOCK_SIZE))
    relu_squared_kernel[grid](x, y, rows, cols, BLOCK_SIZE=BLOCK_SIZE)
    return y
