import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def layer_norm_kernel(x_ptr, mean_ptr, var_ptr, out_ptr, n_elements, eps, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    mean = tl.reduce(tl.sum(x, axis=0), "sum")
    var = tl.reduce(tl.sum(tl.pow(x - mean, 2), axis=0), "sum")
    inv_var = tl.rsqrt(var + eps)
    normed_x = (x - mean) * inv_var
    tl.store(out_ptr + offsets, normed_x, mask=mask)

def solution(x, eps=1e-5):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    layer_norm_kernel[grid](x, out, n, eps, BLOCK_SIZE=1024)
    return out
