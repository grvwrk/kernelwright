import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def layer_norm_kernel(
    x_ptr, output_ptr, mean_ptr, var_ptr, rows, cols, eps,
    BLOCK_SIZE: tl.constexpr, HEAD_SIZE: tl.constexpr
):
    row_id = tl.program_id(0)
    col_id = tl.program_id(1)
    row_start = row_id * BLOCK_SIZE
    col_start = col_id * HEAD_SIZE

    # Load x values
    x = tl.load(x_ptr + row_start * cols + col_id, mask=col_id < cols, boundary_check=0)

    # Compute mean
    mean = tl.sum(x, axis=0) / cols
    tl.store(mean_ptr + row_id, mean)

    # Compute variance
    var = tl.sum((x - mean) ** 2, axis=0) / cols
    tl.store(var_ptr + row_id, var)

    # Compute normalized x
    x_norm = (x - mean) / tl.sqrt(var + eps)
    tl.store(output_ptr + row_start * cols + col_id, x_norm, mask=col_id < cols, boundary_check=0)

def solution(x, eps=1e-5):
    rows, cols = x.shape
    HEAD_SIZE = 1  # Assuming we are working with 1 head for simplicity
    BLOCK_SIZE = 128  # Example block size

    mean = torch.zeros(rows, dtype=torch.float32, device=x.device)
    var = torch.zeros(rows, dtype=torch.float32, device=x.device)
    output = torch.empty_like(x)

    grid = (triton.cdiv(rows, BLOCK_SIZE), triton.cdiv(cols, HEAD_SIZE))
    layer_norm_kernel[grid](x, output, mean, var, rows, cols, eps, BLOCK_SIZE, HEAD_SIZE)

    return output
