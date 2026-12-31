import torch
import triton
import triton.language as tl

import torch
import torch.cuda
import triton
import triton.language as tl

@triton.jit
def relu_tanh_square_kernel(
    x_ptr: tl.Ptr.float32,
    out_ptr: tl.Ptr.float32,
    n_elements: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # Tanh of x
    tanh_x = x * x - 1.0
    tanh_x = (tanh_x + 2.0) / (tanh_x + 1.0)
    
    # ReLU of tanh_x
    relu_tanh_x = tl.where(tanh_x >= 0.0, tanh_x, 0.0)
    
    # Square of relu_tanh_x
    relu_tanh_x_squared = relu_tanh_x * relu_tanh_x
    
    # Store the result
    tl.store(out_ptr + offsets, relu_tanh_x_squared, mask=mask)


def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    relu_tanh_square_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
