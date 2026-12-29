import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def log_softmax_kernel(x, x_max, y, rows, cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    coords = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x_maxv = tl.load(x_max + coords, mask=coords < cols)
    x -= x_maxv
    y -= x_maxv
    exp_x = tl.exp(x)
    exp_x_sum = tl.zeros_like(x_maxv)
    tl.math.reduce(lambda acc, val: acc + val, exp_x, exp_x_sum, tl.math.Sum(), axis=0)
    log_sum_exp = tl.log(exp_x_sum)
    y += log_sum_exp
    tl.store(y + coords, y, mask=coords < cols)

def solution(x):
    rows, cols = x.shape
    x_max = torch.max(x, dim=-1, keepdim=True).values
    y = torch.zeros_like(x)
    grid = lambda meta: (triton.cdiv(rows, meta['BLOCK_SIZE']),)
    log_softmax_kernel[grid](x, x_max, y, rows, cols, BLOCK_SIZE=32)
    return y
