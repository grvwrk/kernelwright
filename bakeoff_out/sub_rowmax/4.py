import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(
    x, 
    x_max, 
    rows, 
    cols, 
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    block_range = min(block_start + BLOCK_SIZE, rows)
    x_ptr = tl.tensor(x, dtype=tl.float32)
    x_max_ptr = tl.tensor(x_max, dtype=tl.float32)

    for i in range(block_start, block_range):
        for j in range(cols):
            x_ptr[i, j] -= x_max_ptr[i]

@triton.jit
def ref_max_kernel(
    x, 
    x_max, 
    rows, 
    cols, 
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    block_range = min(block_start + BLOCK_SIZE, rows)
    x_ptr = tl.tensor(x, dtype=tl.float32)

    for i in range(block_start, block_range):
        x_max_ptr = x_ptr[i, 0]
        for j in range(1, cols):
            x_max_ptr = tl.maximum(x_max_ptr, x_ptr[i, j])
        x_max[i] = x_max_ptr

def solution(x):
    rows, cols = x.shape
    x_max = torch.zeros(rows, device=x.device)
    
    # Find the max values along the last dimension
    num_blocks = (rows + BLOCK_SIZE - 1) // BLOCK_SIZE
    ref_max_kernel[(num_blocks, 1, 1)](x, x_max, rows, cols, BLOCK_SIZE=BLOCK_SIZE)

    # Subtract the max values from the original tensor
    num_blocks = (rows * cols + BLOCK_SIZE * BLOCK_SIZE - 1) // (BLOCK_SIZE * BLOCK_SIZE)
    ref_kernel[(num_blocks, 1, 1)](x, x_max, rows, cols, BLOCK_SIZE=BLOCK_SIZE)

    return x
