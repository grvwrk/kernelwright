import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, out_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    x_row = x_ptr + row * cols * tl.float32(4)
    out_row = out_ptr + row * cols * tl.float32(4)
    
    x = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    if col < cols:
        x[0] = tl.load(x_row + col * tl.float32(4))
    
    tl.sync_mem()
    
    mean_squared = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    if col < cols:
        mean_squared[0] = x[0] * x[0]
    
    tl.sync_mem()
    
    mean_squared_sum = tl.program_synced_mean(mean_squared, 0)
    mean_squared_sum += 1e-6
    rsqrt_mean_squared_sum = tl.rsqrt(mean_squared_sum)
    
    if col < cols:
        tl.store(out_row + col * tl.float32(4), x[0] * rsqrt_mean_squared_sum)
    
    tl.sync_mem()

def solution(x):
    rows, cols = x.shape
    x_ptr = x.data_ptr()
    out = torch.empty_like(x)
    out_ptr = out.data_ptr()
    
    BLOCK_SIZE = 16
    num_warps = (BLOCK_SIZE + 31) // 32
    
    grid = (triton.cdiv(rows, BLOCK_SIZE), cols)
    block = (BLOCK_SIZE, 1)
    
    ref_kernel[grid, block, num_warps](x_ptr, out_ptr, rows, cols, BLOCK_SIZE)
    
    return out
