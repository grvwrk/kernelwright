import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, output_ptr, rows, cols,:block_size_x=32, block_size_y=32):
    x = tl.load(x_ptr + tl.program_id(0) * cols + tl.program_id(1), cache_local=True)
    sigmoid_x = 1.0 / (1.0 + tl.exp(-x))
    output = x * sigmoid_x
    tl.store(output_ptr + tl.program_id(0) * cols + tl.program_id(1), output)

def solution(x):
    rows, cols = x.shape
    output = torch.empty_like(x)
    grid = (triton.cdiv(rows, 32), triton.cdiv(cols, 32))
    block = (32, 32, 1)
    ref_kernel[grid, block](x, output, rows, cols)
    return output
