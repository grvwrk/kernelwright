import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(
    x, 
    output, 
    rows: tl.constexpr, 
    cols: tl.constexpr
):
    pid = tl.program_id(0)
    i = pid // cols
    j = pid % cols
    x_ptr = x + i * cols + j
    max_val = x_ptr[0]
    for k in range(1, cols):
        max_val = tl.max(max_val, x_ptr[k])
    output[i] = max_val

@triton.jit
def max_kernel(
    x, 
    output, 
    rows: tl.constexpr, 
    cols: tl.constexpr
):
    pid = tl.program_id(0)
    i = pid // cols
    j = pid % cols
    x_ptr = x + i * cols + j
    max_val = x_ptr[0]
    for k in range(1, cols):
        max_val = tl.max(max_val, x_ptr[k])
    output[i] = max_val

def solution(x):
    rows, cols = x.shape
    output = torch.empty(rows, dtype=torch.float32, device=x.device)
    grid = lambda meta: (triton.cdiv(rows, meta['block_size']), 1)
    block_size = 128
    ref_kernel[grid, block_size](x, output, rows, cols)
    return output
