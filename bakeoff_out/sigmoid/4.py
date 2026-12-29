import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def sigmoid_kernel(
    x,          # input
    y,          # output
    n_elements, # size of the tensor
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE
    x = x + offsets
    y = y + offsets
    for i in range(BLOCK_SIZE):
        x_val = tl.load(x + i)
        y_val = 1.0 / (1.0 + tl.exp(-x_val))
        tl.store(y + i, y_val)

def solution(x):
    rows, cols = x.shape
    n_elements = rows * cols
    x = x.contiguous()
    y = torch.empty_like(x)
    
    BLOCK_SIZE = 1024
    grid_size = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
    
    sigmoid_kernel[grid_size, BLOCK_SIZE](x, y, n_elements)
    
    return y
