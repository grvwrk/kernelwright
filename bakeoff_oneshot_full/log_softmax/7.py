import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def log_softmax_kernel(x_ptr, out_ptr, n_elements, rows, cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // (cols // BLOCK_SIZE)
    col = pid % (cols // BLOCK_SIZE)
    offsets = row * cols + col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    max_val = tl.max(x, axis=1)
    x = x - max_val
    exp_x = tl.exp(x)
    exp_sum = tl.sum(exp_x, axis=1)
    out = exp_x / exp_sum
    out = -tl.log(out)
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    rows, cols = x.shape
    grid = ((rows * (cols // 1024) + (cols % 1024 != 0)),)
    log_softmax_kernel[grid](x, out, n, rows, cols, BLOCK_SIZE=1024)
    return out
