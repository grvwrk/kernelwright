import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def triton_ref_kernel(
    x_ptr,
    output_ptr,
    rows,
    cols,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    x = tl.load(x_ptr + row * cols + col)
    x2 = x * x
    row_sum = tl.reduce(tl.sum(x2, axis=0), tl.sum)
    row_mean = row_sum / cols
    row_mean_plus_eps = row_mean + 1e-6
    rsqrt_row_mean_plus_eps = tl.rsqrt(row_mean_plus_eps)
    output = x * rsqrt_row_mean_plus_eps
    tl.store(output_ptr + row * cols + col, output)

def solution(x):
    rows, cols = x.shape
    output = torch.zeros_like(x)
    grid = (triton.cdiv(rows, BLOCK_SIZE), triton.cdiv(cols, BLOCK_SIZE))
    triton_ref_kernel[grid](x, output, rows, cols, BLOCK_SIZE=32)
    return output
