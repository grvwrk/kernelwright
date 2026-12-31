import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, y_ptr, out_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row, col = tl.id2range_2d(pid, n_rows, n_cols)
    offsets = row * n_cols + col
    mask = offsets < n_rows * n_cols
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    silu = tl.sigmoid(y) * (1.0 + y * (1.0 - tl.sigmoid(y)))
    ref_value = tl.sigmoid(x + silu)
    tl.store(out_ptr + offsets, ref_value, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n_rows, n_cols = x.shape
    grid = (triton.cdiv(n_rows, 1024), triton.cdiv(n_cols, 1024))
    ref_kernel[grid](x, y, out, n_rows, n_cols, BLOCK_SIZE=1024)
    return out
