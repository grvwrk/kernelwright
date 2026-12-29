import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def layer_norm_kernel(
    x_ptr, x_norm_ptr, weight_ptr, bias_ptr, mean_ptr, var_ptr, rows, cols,
    eps, block_size: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    row_off = row * cols
    x = tl.load(x_ptr + row_off + col)
    mean = tl.zeros_like(x)
    var = tl.zeros_like(x)
    for i in range(block_size):
        mean += x
        var += x * x
    mean /= cols
    var /= cols
    var -= mean * mean
    var = tl.maximum(var, eps)
    var = tl.sqrt(var)
    x_norm = (x - mean) / var
    x_norm *= tl.load(weight_ptr + col)
    x_norm += tl.load(bias_ptr + col)
    tl.store(x_norm_ptr + row_off + col, x_norm)

def solution(x, weight=None, bias=None, eps=1e-5):
    if weight is None:
        weight = torch.ones_like(x, device=x.device)
    if bias is None:
        bias = torch.zeros_like(x, device=x.device)
    rows, cols = x.shape
    x_norm = torch.empty_like(x)
    grid = (triton.cdiv(rows, 32), triton.cdiv(cols, 32))
    block = (32, 32, 1)
    layer_norm_kernel[grid, block](x, x_norm, weight, bias, None, None, rows, cols, eps)
    return x_norm
