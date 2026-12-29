import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def sigmoid_kernel(
    x, output,
    rows: tl.constexpr, cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    coords = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x_loc = coords[None, :] * cols + coords[:, None]
    valid_mask = x_loc < rows * cols

    x_val = tl.load(x + x_loc.to(tl.int32), mask=valid_mask, other=0.0)
    e_x = tl.exp(x_val)
    sig_x = e_x / (1 + e_x)
    tl.store(output + x_loc.to(tl.int32), sig_x, mask=valid_mask)

def solution(x):
    rows, cols = x.shape
    output = torch.zeros_like(x)
    BLOCK_SIZE = 128
    grid = lambda meta: (triton.cdiv(rows, meta['BLOCK_SIZE']), triton.cdiv(cols, meta['BLOCK_SIZE']))
    sigmoid_kernel[grid, BLOCK_SIZE](x, output, rows, cols, BLOCK_SIZE)
    return output
