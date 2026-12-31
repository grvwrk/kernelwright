import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def relu_square_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    relu_y = tl.relu(x)
    relu_x = tl.relu(relu_y)
    out = relu_x ** 2
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    relu_square_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
