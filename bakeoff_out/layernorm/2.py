import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def layer_norm_kernel(x_ptr, mean_ptr, var_ptr, rows, cols, eps, output_ptr, block_size: tl.constexpr):
    row_idx = tl.program_id(0)
    row_start = row_idx * cols
    row_end = row_start + cols

    # Compute mean
    mean = tl.zeros([block_size], dtype=tl.float32)
    for i in range(block_size):
        if row_start + i < row_end:
            mean[i] = x_ptr[row_start + i]
    mean = tl.sum(mean, axis=0) / cols

    # Compute variance
    var = tl.zeros([block_size], dtype=tl.float32)
    for i in range(block_size):
        if row_start + i < row_end:
            var[i] = (x_ptr[row_start + i] - mean) ** 2
    var = tl.sum(var, axis=0) / cols

    # Normalize and scale
    scale = tl.rsqrt(var + eps)
    for i in range(block_size):
        if row_start + i < row_end:
            output_ptr[row_start + i] = (x_ptr[row_start + i] - mean) * scale

def solution(x):
    rows, cols = x.shape
    eps = 1e-5
    mean = torch.zeros(rows, dtype=torch.float32, device=x.device)
    var = torch.zeros(rows, dtype=torch.float32, device=x.device)
    output = torch.zeros_like(x)
    grid = lambda meta: (triton.cdiv(rows, meta['block_size']),)
    layer_norm_kernel[grid](x, mean, var, rows, cols, eps, output, block_size=128)
    return output
