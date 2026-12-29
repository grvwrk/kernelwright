import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(
    x_ptr, y_ptr, output_ptr,
    rows, cols,
   :block_size=128
):
    pid = tl.program_id(axis=0)
    row = pid * block_size + tl.arange(0, block_size)
    col = pid * block_size + tl.arange(0, block_size)
    mask = (row < rows) & (col < cols)
    x = tl.load(x_ptr + row[:, None] * cols + col, mask=mask)
    y = tl.load(y_ptr + row[:, None] * cols + col, mask=mask)
    output = x + y
    tl.store(output_ptr + row[:, None] * cols + col, output, mask=mask)

def solution(x, y):
    rows, cols = x.shape
    output = torch.empty_like(x)
    grid = lambda meta: (triton.cdiv(rows, meta['block_size']), triton.cdiv(cols, meta['block_size']))
    add_kernel[grid](x, y, output, rows, cols)
    return output
