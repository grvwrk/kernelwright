import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def sum_kernel(
    x,          # input tensor
    output,     # output tensor
    rows: tl.constexpr, # number of rows
    cols: tl.constexpr, # number of columns
    BLOCK_SIZE: tl.constexpr=256
):
    pid = tl.program_id(axis=0)  # 1D thread ID
    row = pid * BLOCK_SIZE
    col = tl.program_id(axis=1)

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(0, cols, BLOCK_SIZE):
        x_val = x[row + i, col + i]
        acc += x_val
    output[row + col] = acc

@triton.jit
def sum_kernel_last(
    x,          # input tensor
    output,     # output tensor
    rows: tl.constexpr, # number of rows
    cols: tl.constexpr, # number of columns
    BLOCK_SIZE: tl.constexpr=256
):
    pid = tl.program_id(axis=0)  # 1D thread ID
    row = pid * BLOCK_SIZE
    col = tl.program_id(axis=1)

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(0, cols, BLOCK_SIZE):
        x_val = x[row + i, col + i]
        acc += x_val
    output[row + col] = acc

def solution(x):
    rows, cols = x.shape
    output = torch.zeros(rows, device=x.device, dtype=torch.float32)
    num_blocks = (rows * cols + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_blocks_last = (rows * cols + BLOCK_SIZE - 1) // BLOCK_SIZE

    grid = (num_blocks_last, 1)
    block = (BLOCK_SIZE, 1)
    sum_kernel_last[x, output, grid, block, rows, cols]

    return output
