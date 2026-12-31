import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def ref_kernel(x_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    gelu_value = tl.load(x_ptr + offsets, mask=mask)
    gelu_value = tl.nn.gelu(x).data  # Use torch functional gelu
    negated_gelu_value = -gelu_value
    tl.store(output_ptr + offsets, negated_gelu_value, mask=mask)

def solution(x):
    x = x.contiguous()
    output = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    ref_kernel[grid](x, output, n, BLOCK_SIZE=1024)
    return output
