import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def layer_norm_kernel(x_ptr, y_ptr, mean_ptr, var_ptr, rows, cols, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    x = tl.load(x_ptr + row * cols + col)
    row_sum = tl.shfl_down_sync(0xffffffff, x, 0, cols)
    for offset in range(1, cols):
        row_sum = row_sum + tl.shfl_down_sync(0xffffffff, x, offset, cols)
    mean = row_sum / cols
    tl.store(mean_ptr + row, mean)
    var = 0
    for offset in range(cols):
        dev = x - mean
        var = var + dev * dev
    var = var / cols + eps
    var_inv = tl.rsqrt(var)
    y = (x - mean) * var_inv
    tl.store(y_ptr + row * cols + col, y)

def solution(x):
    rows, cols = x.shape
    x = x.contiguous().cuda()
    y = torch.zeros_like(x)
    mean = torch.zeros((rows,), dtype=torch.float32).cuda()
    var = torch.zeros((rows,), dtype=torch.float32).cuda()
    eps = 1e-5
    block_size = 32
    grid = (triton.cdiv(rows, block_size), triton.cdiv(cols, block_size))
    layer_norm_kernel[grid](x, y, mean, var, rows, cols, eps, block_size)
    return y
