import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def layer_norm_kernel(x_ptr, mean_ptr, var_ptr, out_ptr, rows, cols, eps, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row_start = pid * rows
    row_end = min(row_start + rows, x_ptr.shape[0])
    row_range = row_end - row_start
    
    x_shared = tl.zeros((BLOCK_SIZE, cols), dtype=tl.float32)
    mean_shared = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    var_shared = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    
    tl.store(x_shared + tl.arange(0, cols), tl.load(x_ptr + row_start * cols + tl.arange(0, cols)))
    
    mean_shared = tl.sum(x_shared, axis=0) / cols
    var_shared = tl.sum((x_shared - mean_shared[None, :]) ** 2, axis=0) / cols
    var_shared = tl.maximum(var_shared, eps)
    
    mean_ptr[row_start:row_end] = mean_shared
    var_ptr[row_start:row_end] = var_shared
    
    normalized_x = (x_shared - mean_shared[None, :]) / tl.sqrt(var_shared[None, :])
    
    tl.store(out_ptr + row_start * cols + tl.arange(0, cols), normalized_x)

def solution(x, eps=1e-5):
    x = x.cuda()
    mean = torch.zeros_like(x)
    var = torch.zeros_like(x)
    out = torch.zeros_like(x)
    grid = lambda meta: (triton.cdiv(x.shape[0], meta['BLOCK_SIZE']),)
    
    layer_norm_kernel[grid](x, mean, var, out, x.shape[0], x.shape[1], eps, BLOCK_SIZE=256)
    
    return out
