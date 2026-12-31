import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, y_ptr, out_ptr, n_rows: tl.constexpr, n_cols: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // n_cols
    col = pid % n_cols
    x = tl.load(x_ptr + row * n_cols + col, mask=row < n_rows and col < n_cols)
    y = tl.load(y_ptr + row * n_cols + col, mask=row < n_rows and col < n_cols)
    relu_y = tl.maximum(y, 0.0)
    relu_y = tl.maximum(relu_y, 0.0)
    result = (x * relu_y) ** 2
    mask = row < n_rows and col < n_cols
    tl.store(out_ptr + row * n_cols + col, result, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n_rows, n_cols = x.shape
    grid = (triton.cdiv(n_rows * n_cols, 1024),)
    ref_kernel[grid](x, y, out, n_rows, n_cols, BLOCK_SIZE=1024)
    return out
