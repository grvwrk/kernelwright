import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def kernel(x_ptr, y_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    x = tl.load(x_ptr + row * cols * tl.float32().itemsize + col * tl.float32().itemsize)
    x_squared = x * x
    mean_x_squared = tl.reduce(x_squared, lambda x, y: x + y, axis=1, keepdim=True)
    mean_x_squared = tl.sum(mean_x_squared) / cols
    epsilon = 1e-6
    rsqrt_value = 1 / tl.sqrt(mean_x_squared + epsilon)
    result = x * rsqrt_value
    tl.store(y_ptr + row * cols * tl.float32().itemsize + col * tl.float32().itemsize, result)

def solution(x):
    rows, cols = x.shape
    y = torch.zeros_like(x)
    threads_per_block = (32, 32)
    blocks_per_grid = ((rows + threads_per_block[0] - 1) // threads_per_block[0],
                         (cols + threads_per_block[1] - 1) // threads_per_block[1])
    kernel[blocks_per_grid, threads_per_block](x, y, rows, cols)
    return y
