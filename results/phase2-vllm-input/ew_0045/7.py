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
    x = tl.load(x_ptr + row * n_cols + col, mask=row < n_rows)
    y = tl.load(y_ptr + row * n_cols + col, mask=row < n_rows)
    tmp = x * tl.nn.functional.silu(y)
    tmp = tl.nn.functional.relu(tmp)
    tl.store(out_ptr + row * n_cols + col, tmp, mask=row < n_rows)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n_rows = x.shape[0]
    n_cols = x.shape[1]
    grid = (triton.cdiv(n_rows, BLOCK_SIZE), triton.cdiv(n_cols, BLOCK_SIZE))
    ref_kernel[grid](x, y, out, n_rows, n_cols, BLOCK_SIZE=64)
    return out
