import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(
    x_ptr, y_ptr, output_ptr,
    rows, cols, 
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    block_id = pid * BLOCK_SIZE
    row = block_id
    col = tl.arange(0, BLOCK_SIZE)[:, None]
    
    if row < rows and col < cols:
        x = tl.load(x_ptr + row * cols + col, mask=1)
        y = tl.load(y_ptr + row * cols + col, mask=1)
        output = x * y
        tl.store(output_ptr + row * cols + col, output, mask=1)

def solution(x, y):
    rows, cols = x.shape
    output = torch.zeros_like(x)
    threads_per_block = 32
    grid_size = (rows + threads_per_block - 1) // threads_per_block
    
    ref_kernel[grid_size, threads_per_block](x, y, output, rows, cols)
    return output
