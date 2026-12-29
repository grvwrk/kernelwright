import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, x_max_ptr, rows, cols, block_size: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    row_stride = cols
    if row >= rows or col >= cols:
        return
    x_val = tl.load(x_ptr + row * row_stride + col)
    x_max = tl.load(x_max_ptr + row * row_stride)
    tl.store(x_ptr + row * row_stride + col, x_val - x_max)

def solution(x):
    rows, cols = x.shape
    x_max = torch.max(x, dim=-1, keepdim=True).values
    x_max = x_max.contiguous().cuda()
    x = x.contiguous().cuda()
    threads = (16, 16)
    blocks = (triton.cdiv(rows, threads[0]), triton.cdiv(cols, threads[1]))
    ref_kernel[blocks, threads](x, x_max, rows, cols)
    return x
