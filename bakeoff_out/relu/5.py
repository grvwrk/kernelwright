import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def relu_kernel(x_ptr, output_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    x = tl.load(x_ptr + row * cols + col)
    output = tl.where(x > 0, x, 0)
    tl.store(output_ptr + row * cols + col, output)

def solution(x):
    rows, cols = x.shape
    output = torch.empty_like(x)
    threads_per_block = 32
    blocks_per_grid_x = (rows + threads_per_block - 1) // threads_per_block
    blocks_per_grid_y = (cols + threads_per_block - 1) // threads_per_block
    relu_kernel[blocks_per_grid_x, blocks_per_grid_y, (threads_per_block, threads_per_block)](x.data_ptr(), output.data_ptr(), rows, cols)
    return output
