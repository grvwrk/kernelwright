import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def max_kernel(X, M, ROWS, COLS):
    pid = tl.program_id(axis=0)
    x = pid * ROWS + tl.arange(0, ROWS)
    c = tl.arange(0, COLS)
    X_ptr = tl.make_range(X, ROWS * COLS)
    M_ptr = tl.make_range(M, ROWS)
    tl.store(M_ptr + pid, tl.max(X_ptr + x[:, None] * COLS + c))

def solution(x):
    rows, cols = x.shape
    M = torch.zeros(rows, dtype=torch.float32, device=x.device)
    max_kernel[triton.cdiv(rows, triton.next_power_of_2(32)), 1](x, M, rows, cols)
    return x - M[:, None]
