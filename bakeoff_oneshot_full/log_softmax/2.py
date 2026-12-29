import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def log_softmax_kernel(x_ptr, out_ptr, n_elements, vocab_size, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    max_val = tl.max(x, axis=-1, keepdim=True)
    x_shifted = x - max_val
    exp_x_shifted = tl.exp(x_shifted)
    sum_exp_x_shifted = tl.sum(exp_x_shifted, axis=-1, keepdim=True)
    out = x_shifted - tl.log(sum_exp_x_shifted)
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n, vocab_size = x.shape
    grid = (triton.cdiv(n, 1024),)
    log_softmax_kernel[grid](x, out, n, vocab_size, BLOCK_SIZE=1024)
    return out
