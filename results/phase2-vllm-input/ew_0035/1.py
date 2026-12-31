import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, y_ptr, out_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    pid_row = tl.program_id(0)
    pid_col = tl.program_id(1)
    offsets_row = pid_row * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offsets_col = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = (offsets_row < n_rows) & (offsets_col < n_cols)
    x = tl.load(x_ptr + offsets_row * n_cols + offsets_col, mask=mask)
    y = tl.load(y_ptr + offsets_row * n_cols + offsets_col, mask=mask)
    out = tl.maximum(tl.relu(x), tl.nn.functional.silu(y))
    tl.store(out_ptr + offsets_row * n_cols + offsets_col, out, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n_rows, n_cols = x.shape
    grid = (triton.cdiv(n_rows, 16), triton.cdiv(n_cols, 16))
    ref_kernel[grid](x, y, out, n_rows, n_cols, BLOCK_SIZE=16)
    return out
