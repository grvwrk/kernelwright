import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(
    x_ptr, x_max_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    row = pid * BLOCK_SIZE
    col = tl.program_id(axis=1)
    block_start = row * n_cols + col
    offsets = tl.arange(0, BLOCK_SIZE)[:, None]
    x_indices = block_start + offsets
    x_values = tl.load(x_ptr + x_indices)
    x_max = tl.max(x_values, axis=0)
    tl.store(x_max_ptr + col, x_max)

def solution(x):
    x = x.contiguous()
    n_rows, n_cols = x.shape
    x_max = torch.zeros(n_cols, dtype=torch.float32, device=x.device)
    grid = (triton.cdiv(n_rows, BLOCK_SIZE), n_cols)
    ref_kernel[grid](x, x_max, n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE)
    return x - x_max

# Example usage:
# x = torch.randn(100, 1024, device='cuda')
# result = solution(x)
