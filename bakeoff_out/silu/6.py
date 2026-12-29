import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def sigmoid_kernel(
    x_ptr, y_ptr,
    n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = tl.arange(0, BLOCK_SIZE)
    x_indices = block_start + offsets
    x = tl.load(x_ptr + x_indices, mask=x_indices < n_elements, other=0.0)
    e_x = tl.exp(-x)
    sig_x = 1 / (1 + e_x)
    tl.store(y_ptr + x_indices, sig_x, mask=x_indices < n_elements)

def solution(x):
    rows, cols = x.shape
    n_elements = rows * cols
    x = x.contiguous()
    y = torch.empty_like(x)
    num_warps = 4
    BLOCK_SIZE = 256
    grid_size = (triton.cdiv(n_elements, BLOCK_SIZE),)
    sigmoid_kernel[grid_size, BLOCK_SIZE, num_warps](x, y, n_elements)
    return y
