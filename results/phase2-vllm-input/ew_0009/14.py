import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_kernel(x_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # Implement the gelu function
    # From https://pytorch.org/docs/stable/_modules/torch/nn/functional.html#gelu
    x2 = x * x
    gelu = 0.5 * x * (1 + tl.tanh(0.7978841651025208 * (x + 0.044715 * x2)))
    
    tl.store(output_ptr + offsets, gelu, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out

# Example usage
x = torch.randn(3, 4, device=torch.cuda.current_device())
result = solution(x)
print(result)
