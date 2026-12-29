import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(x_ptr, out_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // (BLOCK_SIZE // rows)
    col = pid % (BLOCK_SIZE // rows)
    offsets = row * cols + col
    x = tl.load(x_ptr + offsets, mask=offsets < rows * cols)
    exp_x = tl.exp(x)
    exp_sum = tl.sum(exp_x, axis=0)
    out = exp_x / exp_sum
    tl.store(out_ptr + offsets, out, mask=offsets < rows * cols)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    rows, cols = x.shape
    grid = (triton.cdiv(rows * cols, 1024),)
    softmax_kernel[grid](x, out, rows, cols, BLOCK_SIZE=1024)
    return out
