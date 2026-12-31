import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    tanh_x = tl.tanh(x)
    gelu_x = 0.5 * tanh_x * (1.0 + tl.tanh(x * 0.5 * x))
    tl.store(out_ptr + offsets, gelu_x, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_tanh_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out

# Test the solution
x = torch.randn(10000, 1000)
result = solution(x)
expected_result = ref(x)
torch.testing.assert_allclose(result, expected_result, rtol=1e-5, atol=1e-5)
