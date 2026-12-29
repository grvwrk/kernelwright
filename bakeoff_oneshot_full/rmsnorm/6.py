import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, out_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    row_off = row * cols
    col_off = col * BLOCK_SIZE
    mask = row_off + col_off < rows * cols
    x = tl.load(x_ptr + row_off + col_off, mask=mask)
    x_squared = x * x
    reduction = tl.sum(x_squared, axis=1)
    reduction = tl.math.rsqrt(reduction + 1e-6)
    reduction = tl.broadcast_to(reduction, (BLOCK_SIZE,))
    tl.store(out_ptr + row_off + col_off, x * reduction, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    rows, cols = x.shape
    grid = (triton.cdiv(rows, 1), triton.cdiv(cols, 1024))
    ref_kernel[grid](x, out, rows, cols, BLOCK_SIZE=1024)
    return out
