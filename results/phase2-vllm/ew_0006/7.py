import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def sigmoid_silu_relu_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    relu_y = tl.relu(y, mask=mask)
    silu_y = 1.0 / (1.0 + tl.exp(-relu_y), mask=mask)
    silu_relu_y = tl.silu(relu_y, mask=mask)
    sigmoid_x = 1.0 / (1.0 + tl.exp(-x), mask=mask)
    out = tl.sigmoid(sigmoid_x + silu_relu_y, mask=mask)
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 512),)
    sigmoid_silu_relu_kernel[grid](x, y, out, n, BLOCK_SIZE=512)
    return out

# Example usage:
# x = torch.randn(1024, 1024)
# y = torch.randn(1024, 1024)
# result = solution(x, y)
