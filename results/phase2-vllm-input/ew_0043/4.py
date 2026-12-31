import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def silu_tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    tanh_x = tl.tanh(x)
    silu_x = tl.nn.functional.softplus(tanh_x, beta=0.0, threshold=2.0)  # for approx. silu
    tl.store(out_ptr + offsets, silu_x, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)  # Adjust block size as needed
    silu_tanh_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out

# Test the solution
x = torch.randn(20, 20, device='cuda')
result = solution(x)
print(result)
