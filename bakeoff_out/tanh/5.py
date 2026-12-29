import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def tanh_kernel(
    X,  # input
    Y,  # output
    N,  # rows
    C,  # cols
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    coords = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = X[coords]
    y = tl.tanh(x)
    Y[coords] = y

@triton.jit
def tanh_kernel_fp32(
    X,  # input
    Y,  # output
    N,  # rows
    C,  # cols
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    coords = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = X[coords]
    y = tl.tanh(x)
    Y[coords] = y

def solution(x):
    rows, cols = x.shape
    x = x.contiguous()
    y = torch.empty_like(x)
    
    num_blocks = (rows * cols + BLOCK_SIZE - 1) // BLOCK_SIZE
    tanh_kernel[(num_blocks, 1, 1)](x, y, rows, cols, BLOCK_SIZE=BLOCK_SIZE)
    
    return y
