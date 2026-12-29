import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, y_ptr, out_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(axis=0)
    col = tl.program_id(axis=1)
    x = tl.load(x_ptr + row * cols + col, mask=col < cols, eviction_policy="evict_last")
    y = tl.load(y_ptr + row * cols + col, mask=col < cols, eviction_policy="evict_last")
    out = 2.0 * x + y
    tl.store(out_ptr + row * cols + col, out, mask=col < cols)

def solution(x, y):
    rows, cols = x.shape
    BLOCK_SIZE = 32
    grid = lambda meta: (triton.cdiv(rows, meta['BLOCK_SIZE']), triton.cdiv(cols, meta['BLOCK_SIZE']))
    out = torch.empty_like(x)
    ref_kernel[grid](x, y, out, rows, cols, BLOCK_SIZE=BLOCK_SIZE)
    return out
