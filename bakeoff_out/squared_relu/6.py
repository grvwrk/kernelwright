import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def relu_square_kernel(
    x_ptr, x_shape, x_strides, output_ptr, output_shape, output_strides,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    grid_size = tl.cdiv(x_shape[0], BLOCK_SIZE)
    row = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row = row.clip(0, x_shape[0])
    col = tl.arange(0, BLOCK_SIZE)
    col = col.clip(0, x_shape[1])

    x_idx = row * x_strides[0] + col * x_strides[1]
    x_val = tl.load(x_ptr + x_idx, mask=row < x_shape[0], other=0.0)

    relu_x = tl.maximum(x_val, 0.0)
    output_val = relu_x * relu_x

    output_idx = row * output_strides[0] + col * output_strides[1]
    tl.store(output_ptr + output_idx, output_val, mask=row < x_shape[0])

def solution(x):
    rows, cols = x.shape
    output = torch.empty_like(x)
    grid_size = (rows + 31) // 32
    relu_square_kernel[grid_size, 32](x, x.shape, x.stride(), output, output.shape, output.stride(), 32)
    return output
