import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def triton_ref_kernel(
    x_ptr, y_ptr, out_ptr,
    rows, cols, 
    X_STRIDE, Y_STRIDE, OUT_STRIDE,
    BLOCK_SIZE_X: tl.constexpr, BLOCK_SIZE_Y: tl.constexpr
):
    pid = tl.program_id(axis=0)
    grid_size = tl.cdiv(rows, BLOCK_SIZE_Y)
    row = pid * BLOCK_SIZE_Y + tl.arange(0, BLOCK_SIZE_Y)
    col = tl.arange(0, BLOCK_SIZE_X)
    row = row[:, None]
    col = col[None, :]
    x_val = tl.load(x_ptr + row * X_STRIDE + col, mask=(row < rows) & (col < cols), eviction_policy='oldest')
    y_val = tl.load(y_ptr + row * Y_STRIDE + col, mask=(row < rows) & (col < cols), eviction_policy='oldest')
    out = 2.0 * x_val + y_val
    tl.store(out_ptr + row * OUT_STRIDE + col, out, mask=(row < rows) & (col < cols))

def solution(x, y):
    rows, cols = x.shape
    out = torch.zeros_like(x)
    X_STRIDE = x.stride(0)
    Y_STRIDE = y.stride(0)
    OUT_STRIDE = out.stride(0)
    BLOCK_SIZE_X = 128
    BLOCK_SIZE_Y = 128
    grid_size = (tl.cdiv(rows, BLOCK_SIZE_Y), tl.cdiv(cols, BLOCK_SIZE_X))
    triton_ref_kernel[(grid_size,)](x, y, out, rows, cols, X_STRIDE, Y_STRIDE, OUT_STRIDE, BLOCK_SIZE_X, BLOCK_SIZE_Y)
    return out
