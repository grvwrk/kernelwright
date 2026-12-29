import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def relu_square_kernel(x_ptr, output_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(axis=0)
    col = tl.program_id(axis=1)
    x = tl.load(x_ptr + row * cols + col, mask=row < rows and col < cols)
    relu_x = tl.where(x > 0, x, 0)
    output = relu_x ** 2
    tl.store(output_ptr + row * cols + col, output, mask=row < rows and col < cols)

def solution(x):
    rows, cols = x.shape
    output = torch.empty_like(x)
    threads_per_block = 32
    blocks_per_grid_x = (cols + threads_per_block - 1) // threads_per_block
    blocks_per_grid_y = (rows + threads_per_block - 1) // threads_per_block
    relu_square_kernel[blocks_per_grid_x, blocks_per_grid_y, threads_per_block](x, output, rows, cols)
    return output
