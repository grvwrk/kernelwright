import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def _ref_kernel(
    x_ptr, output_ptr,
    rows, cols, stride_x, stride_y,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    row = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col = tl.arange(0, BLOCK_SIZE)

    x = tl.load(x_ptr + row[:, None] * stride_y + col[None, :])
    x_squared = x * x
    x_squared_sum = tl.sum(x_squared, axis=1, keepdim=True)

    mean = x_squared_sum / cols
    rsqrt_mean = tl.rsqrt(mean + 1e-6)

    output = x * rsqrt_mean
    tl.store(output_ptr + row[:, None] * stride_y + col[None, :], output)

def solution(x):
    rows, cols = x.shape
    x = x.contiguous()
    output = torch.zeros_like(x)
    threads_per_block = 32
    blocks_per_grid = (rows + threads_per_block - 1) // threads_per_block
    _ref_kernel[blocks_per_grid, threads_per_block](
        x.data_ptr(), output.data_ptr(),
        rows, cols, x.stride(0), x.stride(1),
        BLOCK_SIZE=threads_per_block
    )
    return output
