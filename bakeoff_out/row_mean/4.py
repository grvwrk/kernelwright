import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def mean_kernel(x_ptr, mean_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    x_block = tl.load(x_ptr + row * cols + col * BLOCK_SIZE, mask=col < cols)
    mean_block = x_block.mean(axis=0)
    tl.store(mean_ptr + row * BLOCK_SIZE + col, mean_block, mask=col < BLOCK_SIZE)

def solution(x):
    rows, cols = x.shape
    BLOCK_SIZE = 32
    grid = (triton.cdiv(rows, BLOCK_SIZE), triton.cdiv(cols, BLOCK_SIZE))
    mean_ptr = torch.zeros(rows * BLOCK_SIZE, dtype=torch.float32, device=x.device)
    mean_kernel[grid](x, mean_ptr, rows, cols, BLOCK_SIZE=BLOCK_SIZE)
    mean = mean_ptr[:rows].mean(dim=1)
    return mean
