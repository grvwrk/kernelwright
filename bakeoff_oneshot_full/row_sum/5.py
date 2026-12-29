import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def sum_last_dim_kernel(x_ptr, out_ptr, rows, cols, BLOCK_SIZE_X: tl.constexpr, BLOCK_SIZE_Y: tl.constexpr):
    pid = tl.program_id(0)
    pid_x = pid % (rows // BLOCK_SIZE_X)
    pid_y = pid // (rows // BLOCK_SIZE_X)
    offsets_x = pid_x * BLOCK_SIZE_X + tl.arange(0, BLOCK_SIZE_X)
    offsets_y = pid_y * BLOCK_SIZE_Y + tl.arange(0, BLOCK_SIZE_Y)
    mask_x = offsets_x < rows
    mask_y = offsets_y < cols
    x = tl.load(x_ptr + offsets_x[:, None] * cols + offsets_y[None, :], mask=mask_x[:, None] & mask_y[None, :])
    out = tl.sum(x, axis=1)
    tl.store(out_ptr + offsets_x, out, mask=mask_x)

def solution(x):
    x = x.contiguous()
    out = torch.empty((x.shape[0],), dtype=torch.float32, device=x.device)
    rows, cols = x.shape
    grid = (triton.cdiv(rows, BLOCK_SIZE_X), triton.cdiv(cols, BLOCK_SIZE_Y))
    sum_last_dim_kernel[grid](x, out, rows, cols, BLOCK_SIZE_X=BLOCK_SIZE_X, BLOCK_SIZE_Y=BLOCK_SIZE_Y)
    return out
