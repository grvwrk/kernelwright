import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def sigmoid_kernel(
    x_ptr, y_ptr,
    n_elements: tl.int32,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    grid_size = tl.cdiv(n_elements, BLOCK_SIZE)
    row = pid // grid_size[1]
    col = pid % grid_size[1]
    row_stride = grid_size[1]
    x = tl.load(x_ptr + row * row_stride * BLOCK_SIZE + col * BLOCK_SIZE)
    y = 1 / (1 + tl.exp(-x))
    tl.store(y_ptr + row * row_stride * BLOCK_SIZE + col * BLOCK_SIZE, y)

def solution(x):
    y = torch.zeros_like(x)
    BLOCK_SIZE = 1024
    num_elements = x.numel()
    grid_size = (tl.cdiv(num_elements, BLOCK_SIZE), 1)
    sigmoid_kernel[grid_size, BLOCK_SIZE](x, y, num_elements, BLOCK_SIZE)
    return y
