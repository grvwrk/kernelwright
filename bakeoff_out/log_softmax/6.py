import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def log_softmax_kernel(
    X, 
    LogSoftmaxOuput,
    rows: tl.int32,
    cols: tl.int32,
    BLOCK_SIZE: tl.constexpr,
):
    row_id = tl.program_id(axis=0)
    col_id = tl.program_id(axis=1)
    row_start = row_id * BLOCK_SIZE
    col_start = col_id * BLOCK_SIZE
    row_end = row_start + BLOCK_SIZE
    col_end = col_start + BLOCK_SIZE

    X_row = X[row_start:row_end, col_start:col_end]
    max_val = tl.max(X_row, axis=1)
    max_val = tl.broadcast(max_val[:, None], X_row.shape)
    exp_vals = tl.exp(X_row - max_val)
    exp_sum = tl.sum(exp_vals, axis=1)
    exp_sum = tl.broadcast(exp_sum[:, None], X_row.shape)
    log_softmax_vals = X_row - max_val - tl.log(exp_sum)
    LogSoftmaxOuput[row_start:row_end, col_start:col_end] = log_softmax_vals

def solution(x):
    rows, cols = x.shape
    BLOCK_SIZE = 32
    grid = (triton.cdiv(rows, BLOCK_SIZE), triton.cdiv(cols, BLOCK_SIZE))
    log_softmax_output = torch.empty_like(x)
    log_softmax_kernel[grid](x, log_softmax_output, rows, cols, BLOCK_SIZE=BLOCK_SIZE)
    return log_softmax_output
