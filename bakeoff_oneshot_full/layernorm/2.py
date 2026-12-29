import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def layer_norm_kernel(x_ptr, mean_ptr, var_ptr, gamma_ptr, beta_ptr, out_ptr, n_elements, eps, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    mean = tl.load(mean_ptr + offsets, mask=mask)
    var = tl.load(var_ptr + offsets, mask=mask)
    gamma = tl.load(gamma_ptr + offsets, mask=mask)
    beta = tl.load(beta_ptr + offsets, mask=mask)
    x_hat = (x - mean) / tl.sqrt(var + eps)
    y = gamma * x_hat + beta
    tl.store(out_ptr + offsets, y, mask=mask)

def solution(x):
    x = x.contiguous()
    mean = torch.zeros_like(x).cuda()
    var = torch.zeros_like(x).cuda()
    gamma = torch.ones_like(x).cuda()
    beta = torch.zeros_like(x).cuda()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    layer_norm_kernel[grid](x, mean, var, gamma, beta, out, n, 1e-5, BLOCK_SIZE=1024)
    return out
