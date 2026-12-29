import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, x_shape, output_ptr, block_size: tl.constexpr):
    pid = tl.program_id(axis=0)
    row = pid * block_size
    grid_rows = tl.cdiv(x_shape[0], block_size)
    if row >= grid_rows:
        return
    x_row = tl.load(x_ptr + row * x_shape[1], mask=row < x_shape[0], boundary_check=True)
    max_val = tl.max(x_row)
    tl.store(output_ptr + row, max_val)

def solution(x):
    rows, cols = x.shape
    output = torch.empty(rows, dtype=torch.float32, device=x.device)
    block_size = 32
    grid_size = (rows + block_size - 1) // block_size
    ref_kernel[grid_size, 1, block_size](x, x.shape, output, block_size)
    return output
