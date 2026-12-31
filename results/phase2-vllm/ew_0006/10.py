import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def sig_ref_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    relu_y = tl.relu(y)
    silu_y = tl.sigmoid(relu_y)
    silu_y_plus_x = silu_y + x
    sigmoid_silu_y_plus_x = tl.sigmoid(silu_y_plus_x)
    tl.store(out_ptr + offsets, sigmoid_silu_y_plus_x, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    sig_ref_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out

# Example usage:
x = torch.randn(64, 64, dtype=torch.float32, device='cuda')
y = torch.randn(64, 64, dtype=torch.float32, device='cuda')
result = solution(x, y)
print(result)
