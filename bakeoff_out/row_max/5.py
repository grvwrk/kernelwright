import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(
    x,
    x_max,
    rows: tl.program_id(0),
    cols: tl.program_id(1),
    row_stride: tl.program_desc_in(0),
    col_stride: tl.program_desc_in(1),
):
    tid = tl.arange(0, 256)
    row = rows * row_stride + tid // col_stride
    col = cols * col_stride + tid % col_stride
    mask = row < rows * row_stride and col < cols * col_stride
    x_val = tl.load(x + row * row_stride + col, mask=mask)
    tl.store(x_max + row, tl.max(x_val, tl.load(x_max + row, mask=mask)), mask=mask)

def solution(x):
    rows, cols = x.shape
    x_max = torch.zeros(rows, dtype=torch.float32, device=x.device)
    grid = lambda meta: (triton.cdiv(rows, meta['rows']), triton.cdiv(cols, meta['cols']))
    ref_kernel[grid](x, x_max, rows, cols, x.stride(0), x.stride(1))
    return x_max
