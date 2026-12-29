import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def layer_norm_kernel(
    X, Y, W, B, M, S, N,
    rows, cols,
    eps: tl.float32,
    stride_row: tl.int32,
    stride_col: tl.int32,
    stride_W: tl.int32,
    stride_B: tl.int32,
    stride_M: tl.int32,
    stride_S: tl.int32,
    BLOCK_SIZE: tl.constexpr(int)):
    
    row = tl.program_id(0)
    col = tl.program_id(1)
    
    x = X[row * stride_row + col * stride_col]
    mean = 0.0
    var = 0.0
    
    for i in range(BLOCK_SIZE):
        mean += x
        var += x * x
        x = X[row * stride_row + (col + i) * stride_col]
    
    mean /= BLOCK_SIZE
    var /= BLOCK_SIZE
    
    x = X[row * stride_row + col * stride_col]
    x -= mean
    x /= tl.sqrt(var + eps)
    x *= W[col * stride_W]
    x += B[col * stride_B]
    
    Y[row * stride_row + col * stride_col] = x


def solution(x):
    rows, cols = x.shape
    eps = 1e-5
    mean = torch.zeros((cols,), device=x.device, dtype=torch.float32)
    var = torch.zeros((cols,), device=x.device, dtype=torch.float32)
    
    grid = lambda meta: (triton.cdiv(rows, meta['BLOCK_SIZE']), cols)
    layer_norm_kernel[grid](x, mean, var, x, mean, var, cols,
                            rows, cols,
                            eps, x.stride(0), x.stride(1), 1, 1, 1, 1, 1, 32)
    
    return mean, var
