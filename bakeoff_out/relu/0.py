import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def relu_kernel(
    x_ptr,  # pointer to input tensor
    y_ptr,  # pointer to output tensor
    n_elements,  # size of the tensor
    BLOCK_SIZE: tl.constexpr,  # block size
):
    pid = tl.program_id(0)  # get program ID
    block_start = pid * BLOCK_SIZE  # start index of the block
    x_block = tl.load(x_ptr + block_start, mask=block_start < n_elements)  # load block of data from x
    y_block = tl.maximum(x_block, 0)  # apply relu function
    tl.store(y_ptr + block_start, y_block, mask=block_start < n_elements)  # store result to y

def solution(x):
    rows, cols = x.shape
    n_elements = rows * cols
    x_device = x.contiguous().cuda()
    y_device = torch.empty_like(x_device)
    BLOCK_SIZE = 256  # set block size
    grid_size = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE  # compute grid size
    relu_kernel[grid_size, BLOCK_SIZE](x_device, y_device, n_elements)  # launch kernel
    return y_device
