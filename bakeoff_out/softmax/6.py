import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(
    x_ptr, output_ptr,
    rows, cols, row_stride, col_stride,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    row_start = pid * BLOCK_SIZE
    row_end = min(row_start + BLOCK_SIZE, rows)
    row = tl.arange(0, row_end - row_start)
    col = tl.arange(0, cols)

    # Load data into shared memory
    x = tl.load(x_ptr + row[:, None] * row_stride + col[None, :], mask=row < row_end)

    # Compute max for normalization
    max_val = tl.max(x, axis=1)
    x -= max_val[:, None]

    # Compute exponentials
    exp_x = tl.exp(x)

    # Compute sum of exponentials
    exp_sum = tl.sum(exp_x, axis=1)
    inv_exp_sum = 1.0 / exp_sum

    # Compute softmax
    output = exp_x * inv_exp_sum[:, None]

    # Store output
    tl.store(output_ptr + row[:, None] * row_stride + col[None, :], output, mask=row < row_end)

def solution(x):
    rows, cols = x.shape
    dtype = x.dtype
    x_ptr = x.data_ptr()
    output_ptr = torch.empty_like(x).data_ptr()
    block_size = 128
    grid = (rows + block_size - 1) // block_size
    softmax_kernel[(grid,)](x_ptr, output_ptr, rows, cols, rows, cols, block_size)
    return torch.from_numpy(np.array(output_ptr, dtype=dtype))
