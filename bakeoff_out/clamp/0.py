import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def clamp_kernel(
    x_ptr,  # pointer to the input tensor
    y_ptr,  # pointer to the output tensor
    N,      # number of rows
    C,      # number of columns
    BLOCK_SIZE: tl.constexpr  # block size for row-wise processing
):
    pid = tl.program_id(axis=0)  # id of the program along the 0th dimension (rows)
    row = pid * BLOCK_SIZE  # calculate the starting row for this program
    col = tl.program_id(axis=1)  # id of the program along the 1st dimension (columns)
    coords = row + col  # calculate the linear index

    x = tl.load(x_ptr + coords * N)  # load the input element
    y = tl.max(tl.min(x, 1.0), -1.0)  # clamp the value between -1.0 and 1.0
    tl.store(y_ptr + coords * N, y)  # store the clamped value

def solution(x):
    N, C = x.shape  # get the shape of the input tensor
    BLOCK_SIZE = 128  # define the block size for row-wise processing

    y = torch.zeros_like(x)  # create an output tensor filled with zeros
    grid = (N + BLOCK_SIZE - 1) // BLOCK_SIZE, C  # calculate the grid size

    clamp_kernel[grid, BLOCK_SIZE](x, y, N, C, BLOCK_SIZE=BLOCK_SIZE)  # launch the kernel

    return y  # return the output tensor
