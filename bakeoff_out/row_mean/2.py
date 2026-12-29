import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def mean_kernel(x_ptr, output_ptr, rows, cols, x_stride, col_stride,:block_size=256):
    pid = tl.program_id(0)
    row = pid * block_size + tl.arange(0, block_size)
    col = tl.arange(0, block_size)

    x = tl.load(x_ptr + row[:, None] * x_stride + col[None, :] * col_stride, mask=row < rows and col < cols)
    mean = tl.sum(x, axis=1) / cols
    tl.store(output_ptr + row, mean, mask=row < rows)

def solution(x):
    rows, cols = x.shape
    x_stride = cols
    output = torch.zeros(rows, dtype=torch.float32, device=x.device)
    mean_kernel[rows // 256 + 1, 1](x.data_ptr(), output.data_ptr(), rows, cols, x_stride, x_stride)
    return output
