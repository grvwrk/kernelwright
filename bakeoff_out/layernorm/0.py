import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def layer_norm_kernel(x_ptr, mean_ptr, var_ptr, output_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    row_id = tl.program_id(0)
    col_id = tl.program_id(1)
    row_start = row_id * BLOCK_SIZE
    row_end = row_start + BLOCK_SIZE
    col_start = col_id * BLOCK_SIZE
    col_end = col_start + BLOCK_SIZE
    
    sums = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    squares = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for col in range(col_start, min(col_end, cols)):
        x = tl.load(x_ptr + row_start * cols + col)
        sums += x
        squares += x * x
    mean = sums / cols
    var = squares / cols - mean * mean
    
    for col in range(col_start, min(col_end, cols)):
        x = tl.load(x_ptr + row_start * cols + col)
        y = (x - mean) / tl.sqrt(var + 1e-5)
        tl.store(output_ptr + row_start * cols + col, y)
    mean_ptr[row_id] = mean
    var_ptr[row_id] = var

def solution(x):
    rows, cols = x.shape
    means = torch.zeros((rows,), dtype=torch.float32, device=x.device)
    vars = torch.zeros((rows,), dtype=torch.float32, device=x.device)
    output = torch.empty_like(x)
    num_warps = 4
    num_blocks = (rows + num_warps - 1) // num_warps
    grid = (num_blocks, cols)
    block = (num_warps, 1)
    layer_norm_kernel[grid, block](x, means, vars, output, rows, cols, BLOCK_SIZE=32)
    return output
