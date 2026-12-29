import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(x_ptr, out_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // (cols // BLOCK_SIZE)
    col = pid % (cols // BLOCK_SIZE)
    offsets = row * cols + col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < rows * cols
    x = tl.load(x_ptr + offsets, mask=mask)
    max_x = tl.max(x, axis=1, mask=mask)
    max_x = tl.broadcasted_load(max_x, (rows, 1))
    exp_x = tl.exp(x - max_x)
    sum_exp_x = tl.sum(exp_x, axis=1, mask=mask)
    sum_exp_x = tl.broadcasted_load(sum_exp_x, (rows, 1))
    out = exp_x / sum_exp_x
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    rows, cols = x.shape
    grid = (triton.cdiv(rows * cols, BLOCK_SIZE),)
    softmax_kernel[grid](x, out, rows, cols, BLOCK_SIZE=BLOCK_SIZE)
    return out
