import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

# Constants to define the workgroup size
BLOCK_SIZE = 1024

# Define the triton kernel for implementing ref(x)
@triton.jit
def ref_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # Custom GELU implementation
    gelu_c = 0.5
    gelu_l = 0.34814091511204328
    gelu_a = 0.4
    gelu_s = 0.044715
    gelu_r = 0.06850045750226337
    gelu_k = 0.01264847135431623

    gelu = gelu_c * x * (gelu_l + x * (gelu_a + x * (gelu_s + x * (gelu_r + x * gelu_k)))))
    sig = 1.0 / (1 + (1 - x) * (1 - x))
    
    tl.store(out_ptr + offsets, gelu + sig, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    ref_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
    return out
