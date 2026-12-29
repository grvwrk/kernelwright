import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def layer_norm_kernel(x_ptr, out_ptr, mean_ptr, var_ptr, n_elements, eps, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    mean = tl.load(mean_ptr, mask=mask)
    var = tl.load(var_ptr, mask=mask)
    x_norm = (x - mean) / tl.sqrt(var + eps)
    tl.store(out_ptr + offsets, x_norm, mask=mask)

def solution(x, eps=1e-5):
    x = x.contiguous()
    mean = torch.mean(x, dim=-1, keepdim=True)
    var = torch.var(x, dim=-1, keepdim=True)
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    layer_norm_kernel[grid](x, out, mean, var, n, eps, BLOCK_SIZE=1024)
    return out
