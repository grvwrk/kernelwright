import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(
    x_ptr, x_max_ptr, rows, cols, x_stride, x_max_stride, num_warps=1, num_warps=1
):
    pid = tl.program_id(axis=0)
    row = pid
    base = row * x_stride
    x_max = tl.load(x_max_ptr + row * x_max_stride, mask=row < rows, eviction_policy="oldest")
    for col in range(cols):
        val = tl.load(x_ptr + base + col, mask=col < cols, eviction_policy="oldest")
        tl.store(x_ptr + base + col, val - x_max, mask=col < cols, eviction_policy="oldest")

@triton.jit
def solution(x):
    rows, cols = x.shape
    x_ptr = x.data_ptr()
    x_max_ptr = x.data_ptr() + rows * cols * x.itemsize
    x_max = x.max(dim=-1, keepdim=True).values
    x_max_ptr = x_max_ptr + x_max.stride(-1) * x_max.itemsize
    grid = lambda meta: (triton.cdiv(rows, meta['block'][0]),)
    ref_kernel[grid](x_ptr, x_max_ptr, rows, cols, x.stride(-1), x_max.stride(-1))
    return x
