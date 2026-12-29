import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_kernel(
    X,          # input tensor
    X_out,      # output tensor
    rows: tl.constexpr, # number of rows
    cols: tl.constexpr, # number of columns
    BLOCK_SIZE: tl.constexpr=32 # block size for X and X_out
):
    row = tl.program_id(axis=0)
    col = tl.program_id(axis=1)
    x = tl.load(X + row * cols + col)
    
    # Approximation of the GELU function
    a = 0.044715
    b = 0.091489
    c = 0.182171
    d = 0.358084
    e = 0.460172
    f = 0.231644
    k = 1.188038
    x_cubed = x * x * x
    x_cubed_sigmoid = 1.0 / (1.0 + tl.exp(-k * x_cubed))
    x_cubed_sigmoid -= 0.5
    x_cubed_sigmoid *= 2.0
    x_cubed_sigmoid = x_cubed_sigmoid * x_cubed_sigmoid * x_cubed_sigmoid
    x_cubed_sigmoid *= e
    x_cubed_sigmoid += f
    x_cubed_sigmoid *= d
    x_cubed_sigmoid += c
    x_cubed_sigmoid *= b
    x_cubed_sigmoid += a
    x_cubed_sigmoid *= x
    x_cubed_sigmoid = x + x_cubed_sigmoid * x_cubed
    
    tl.store(X_out + row * cols + col, x_cubed_sigmoid)

def solution(x):
    rows = x.shape[0]
    cols = x.shape[1]
    X_out = torch.empty_like(x)
    X_out = X_out.to(x.device)
    
    grid = lambda meta: (
        tl.cdiv(rows, meta['BLOCK_SIZE']),
        tl.cdiv(cols, meta['BLOCK_SIZE'])
    )
    
    gelu_kernel[grid](
        x, X_out, rows, cols,
        BLOCK_SIZE=32
    )
    
    return X_out
