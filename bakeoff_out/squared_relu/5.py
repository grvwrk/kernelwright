import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def relu_squared_kernel(
    X,  # input tensor
    Y,  # output tensor
    rows: tl.int32,
    cols: tl.int32,
    X_ptr: tl.tensor,  # pointer to the input tensor
    Y_ptr: tl.tensor,  # pointer to the output tensor
):
    # 1D thread index
    pid = tl.program_id(axis=0)
    # number of threads per program
    num_threads = tl.num_programs()
    # 2D block index
    row = pid // cols
    col = pid % cols
    # 2D block shape
    grid_rows = rows // num_threads
    grid_cols = cols // num_threads
    # block offset
    row_off = row * grid_rows
    col_off = col * grid_cols
    # 2D block stride
    row_stride = grid_rows
    col_stride = grid_cols

    for i in range(row_off, rows, row_stride):
        for j in range(col_off, cols, col_stride):
            x = tl.load(X_ptr + i * cols + j)
            y = tl.max(x, 0)  # relu(x)
            y = y * y  # y ** 2
            tl.store(Y_ptr + i * cols + j, y)

def solution(x):
    rows, cols = x.shape
    X_ptr = x.data_ptr()
    Y_ptr = torch.zeros_like(x).data_ptr()
    Y = torch.zeros_like(x)

    block_size = 32
    num_blocks = (rows * cols + block_size - 1) // block_size
    relu_squared_kernel[num_blocks, block_size](x, Y, rows, cols, X_ptr, Y_ptr)
    return Y
