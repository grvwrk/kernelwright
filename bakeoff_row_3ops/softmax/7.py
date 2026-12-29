import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(x_ptr, out_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // BLOCK_SIZE
    col = pid % BLOCK_SIZE
    row_offset = row * cols
    x = tl.load(x_ptr + row_offset + col)
    
    # Compute the maximum value in the row
    max_val = tl.max(tl.load(x_ptr + row_offset + tl.arange(0, cols)))
    exp_x = tl.exp(x - max_val)
    
    # Compute the sum of the exponentials
    row_sum = tl.zeros(1, dtype=tl.float32)
    tl.atomic_add(row_sum, exp_x)
    
    # Compute the softmax
    out = exp_x / row_sum
    tl.store(out_ptr + row_offset + col, out)

def solution(x):
    x = x.contiguous()
    rows, cols = x.shape
    out = torch.empty_like(x)
    BLOCK_SIZE = triton.next_power_of_2(cols)
    grid = (triton.cdiv(rows * cols, BLOCK_SIZE),)
    softmax_kernel[grid](x, out, rows, cols, BLOCK_SIZE=BLOCK_SIZE)
    return out
