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
    rows,
    cols,
    stride_x_row,
    stride_x_col,
    stride_y_row,
    stride_y_col,
    block_size: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    x_idx = row * stride_x_row + col * stride_x_col
    y_idx = row * stride_y_row + col * stride_y_col

    x = tl.load(x_ptr + x_idx, mask=x_idx < rows * cols, other=0.0)
    y = tl.max(x, 0.01 * x)
    tl.store(y_ptr + y_idx, y, mask=y_idx < rows * cols)

def solution(x):
    x_np = x.numpy()
    rows, cols = x_np.shape
    x_ptr = x.data_ptr()
    y_ptr = torch.empty_like(x).data_ptr()

    grid = (triton.cdiv(rows, 32), triton.cdiv(cols, 32))
    block_size = (32, 32, 1)

    leaky_relu_kernel[grid, block_size](
        x_ptr,
        y_ptr,
        rows,
        cols,
        x.stride(0),
        x.stride(1),
        y.stride(0),
        y.stride(1),
        block_size
    )

    return torch.from_numpy(y_ptr)
