import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    relu_x = tl.maximum(x, 0.0)  # torch.relu
    squared_relu_x = relu_x * relu_x  # (relu_x ** 2)
    combined = squared_relu_x + x  # (relu_x ** 2) + x
    silu = combined / (1.0 + tl.relu(1.0 - combined))  # torch.nn.functional.silu
    final_output = silu * x  # final_output = (silu * x)
    tl.store(out_ptr + offsets, final_output, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
