import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_relu_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    abs_y = tl.maximum(y, 0)  # torch.relu(torch.abs(y))
    max_x = tl.maximum(x, abs_y)  # torch.maximum(x, torch.relu(torch.abs(y)))
    max_x_gelu = tl.where(max_x > 0.0, 0.5 * max_x * (1 + max_x * max_x), 0.0)  # torch.nn.functional.gelu(max_x)
    tl.store(out_ptr + offsets, max_x_gelu, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_relu_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
