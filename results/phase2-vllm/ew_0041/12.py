import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    silu_x = x * (1.0 + 0.1 * x * x)
    gelu = 0.5 * silu_x * (1.0 + 0.045 * silu_x * silu_x)
    tanh = tl.tanh(gelu)
    out = tanh
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x, y):
    x = x.contiguous().cuda()
    y = y.contiguous().cuda()
    out = torch.empty_like(x, dtype=torch.float32, device=torch.cuda.current_device())
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
