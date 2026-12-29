import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(
    x_ptr, x_shape, x_strides, out_ptr, block_size: tl.constexpr
):
    pid = tl.program_id(0)
    x_offset = pid * block_size
    x_max = x_shape[0] * x_shape[1]
    tl.loop(x_max, lambda i: tl.store(out_ptr + i, tl.load(x_ptr + i).sum()), block_size=block_size)

def solution(x):
    assert x.is_cuda
    rows, cols = x.shape
    block_size = 128
    grid = (triton.cdiv(rows * cols, block_size), 1)
    output = torch.zeros(rows, dtype=torch.float32, device=x.device)
    ref_kernel[grid](x, torch.tensor([rows, cols], device=x.device), torch.tensor([cols, 1], device=x.device), output, block_size=block_size)
    return output
