import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def clamp_kernel(
    x_ptr, 
    y_ptr, 
    n_elements, 
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    coords = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = coords < n_elements
    x = tl.load(x_ptr + coords, mask=mask)
    y = tl.where(x < -1.0, -1.0, tl.where(x > 1.0, 1.0, x))
    tl.store(y_ptr + coords, y, mask=mask)

def solution(x):
    rows, cols = x.shape
    n_elements = rows * cols
    x_ptr = x.data_ptr()
    y = torch.empty_like(x)
    y_ptr = y.data_ptr()
    BLOCK_SIZE = 1024
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    clamp_kernel[grid](x_ptr, y_ptr, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return y
