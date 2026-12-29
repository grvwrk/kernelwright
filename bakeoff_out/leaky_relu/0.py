import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def leaky_relu_kernel(
    x_ptr, 
    y_ptr, 
    rows: tl.int32, 
    cols: tl.int32,
    stride: tl.int32,
    leaky_slope: tl.float32,
    BLOCK_SIZE: tl.constexpr(128)
):
    row = tl.program_id(axis=0)
    col = tl.program_id(axis=1)
    coords = row * stride + col
    x = tl.load(x_ptr + coords)
    y = tl.where(x > 0, x, x * leaky_slope)
    tl.store(y_ptr + coords, y)

def solution(x):
    assert x.is_cuda
    rows, cols = x.shape
    stride = x.stride(0)
    leaky_slope = 0.01
    y = torch.zeros_like(x)
    threads = (128, 1)
    blocks = ((rows + threads[0] - 1) // threads[0], (cols + threads[1] - 1) // threads[1])
    leaky_relu_kernel[blocks, threads](x, y, rows, cols, stride, leaky_slope)
    return y
