import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(
    x_ptr, y_ptr, out_ptr, rows, cols, 
    BLOCK_SIZE: tl.constexpr, ROW_SIZE: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    x = tl.load(x_ptr + row * ROW_SIZE + col, mask=row < rows and col < cols, eviction_policy="oldest")
    y = tl.load(y_ptr + row * ROW_SIZE + col, mask=row < rows and col < cols, eviction_policy="oldest")
    out = x * y
    tl.store(out_ptr + row * ROW_SIZE + col, out, mask=row < rows and col < cols)

def solution(x, y):
    rows, cols = x.shape
    block_size = 32
    grid = ((rows + block_size - 1) // block_size, (cols + block_size - 1) // block_size)
    out = torch.zeros_like(x)
    ref_kernel[grid](x, y, out, rows, cols, block_size=block_size, ROW_SIZE=cols)
    return out
