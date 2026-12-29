import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def log_softmax_kernel(
    X,  # input tensor
    log_result,  # output tensor
    rows,  # number of rows
    cols,  # number of columns
    pid=triton.program_id(axis=0),  # GPU block ID
    grid_size=triton.grid_size(axis=0),  # total number of blocks
):
    row_start = pid * rows // grid_size
    row_end = (pid + 1) * rows // grid_size
    row = tl.arange(0, rows)
    col = tl.arange(0, cols)
    row = row[(row_start <= row) & (row < row_end)]
    max_val = tl.max(X[row, :])
    exp_values = tl.exp(X[row, :] - max_val)
    sum_exp = tl.sum(exp_values)
    log_values = X[row, :] - max_val - tl.log(sum_exp)
    log_result[row, :] = log_values

def solution(x):
    rows, cols = x.shape
    x_gpu = x.cuda()
    log_result_gpu = torch.empty_like(x_gpu)
    block_size = 1024
    grid_size = (rows + block_size - 1) // block_size
    log_softmax_kernel[grid_size, block_size](x_gpu, log_result_gpu, rows, cols)
    return log_result_gpu
