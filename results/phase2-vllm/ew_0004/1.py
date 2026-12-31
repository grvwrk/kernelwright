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
    tanh_x = tl.tanh(x)
    relu_x = tl.relu(tanh_x)
    squared_x = tl.mul(relu_x, relu_x)
    if tl.program_id(1) == 0:
        # Only write to global memory from the first warp
        tl.store(out_ptr + offsets, squared_x, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024), 1)
    ref_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
