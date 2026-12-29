import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(x_ptr, out_ptr, n_rows, n_cols, stride_row, BLOCK_SIZE_ROWS: tl.constexpr, BLOCK_SIZE_COLS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    offset = row * stride_row + col
    offsets_col = col * BLOCK_SIZE_COLS + tl.arange(0, BLOCK_SIZE_COLS)
    mask_col = offsets_col < n_cols
    x_col = tl.load(x_ptr + offset, mask=mask_col)
    exp_x_col = tl.exp(x_col)
    sum_exp_x_col = tl.sum(exp_x_col, axis=0)
    tl.store(out_ptr + offset, exp_x_col / sum_exp_x_col, mask=mask_col)

def solution(x):
    x = x.contiguous()
    n_rows, n_cols = x.shape
    out = torch.empty_like(x)
    BLOCK_SIZE_ROWS = 1
    BLOCK_SIZE_COLS = triton.next_power_of_2(n_cols)
    grid = (triton.cdiv(n_rows, BLOCK_SIZE_ROWS), triton.cdiv(n_cols, BLOCK_SIZE_COLS))
    softmax_kernel[grid](x, out, n_rows, n_cols, x.stride(0), BLOCK_SIZE_ROWS=BLOCK_SIZE_ROWS, BLOCK_SIZE_COLS=BLOCK_SIZE_COLS)
    return out
