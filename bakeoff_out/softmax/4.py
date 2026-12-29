import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(
    X_ptr, 
    Y_ptr, 
    rows, 
    cols, 
    BLOCK_SIZE: tl.constexpr
):
    row_id = tl.program_id(0)
    col_id = tl.program_id(1)
    
    row_off = row_id * cols
    col_off = col_id * BLOCK_SIZE
    local_X = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    
    # Load data into shared memory
    for i in range(BLOCK_SIZE):
        idx = row_off + col_off + i
        if idx < cols * rows:
            local_X[i] = tl.load(X_ptr + idx)
    
    # Softmax computation
    local_X -= tl.max(local_X, axis=0)
    exp_X = tl.exp(local_X)
    sum_exp_X = tl.sum(exp_X, axis=0)
    local_Y = exp_X / sum_exp_X
    
    # Write back to global memory
    for i in range(BLOCK_SIZE):
        idx = row_off + col_off + i
        if idx < cols * rows:
            tl.store(Y_ptr + idx, local_Y[i])

def solution(X):
    rows, cols = X.shape
    Y = torch.empty_like(X)
    
    block_size = 128
    grid = (triton.cdiv(rows, block_size), triton.cdiv(cols, block_size))
    softmax_kernel[grid, (block_size, 1, 1)](X, Y, rows, cols, block_size)
    
    return Y
