import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, y_ptr, out_ptr, rows: tl.constexpr, cols: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid / cols
    col = pid % cols
    x = tl.load(x_ptr + row * cols + col, mask=tl.idiv(row * cols + col, rows))
    y = tl.load(y_ptr + row * cols + col, mask=tl.idiv(row * cols + col, rows))
    x_y = x * y
    rif_value = tl.nn.functional.silu(x_y)
    tl.store(out_ptr + row * cols + col, tl.tensor(tl.maximum(rif_value, 0.0)), mask=tl.idiv(row * cols + col, rows))

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n_rows = x.shape[0]
    n_cols = x.shape[1]
    grid = (triton.cdiv(n_rows, 1024), triton.cdiv(n_cols, 1024))
    ref_kernel[grid](x, y, out, n_rows, n_cols, BLOCK_SIZE=1024)
    return out
