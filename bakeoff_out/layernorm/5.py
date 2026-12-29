import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def layer_norm_kernel(
    X, 
    mean, 
    inv_var, 
    Y,
    rows, 
    cols, 
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    
    x = X[row, col]
    mean_x = tl.load(mean + row * cols + col)
    inv_var_x = tl.load(inv_var + row * cols + col)
    
    y = (x - mean_x) * inv_var_x + eps
    tl.store(Y + row * cols + col, y)

def solution(x):
    rows, cols = x.shape
    eps = 1e-5
    x = x.contiguous()
    
    mean = torch.zeros(rows, device=x.device, dtype=x.dtype)
    inv_var = torch.zeros(rows, device=x.device, dtype=x.dtype)
    
    grid = lambda meta: (
        triton.div_ceil(rows, meta['BLOCK_SIZE']),
        triton.div_ceil(cols, meta['BLOCK_SIZE']),
    )
    
    layer_norm_kernel[grid](
        x,
        mean,
        inv_var,
        x,
        rows,
        cols,
        eps,
        BLOCK_SIZE=32,
    )
    
    return x
