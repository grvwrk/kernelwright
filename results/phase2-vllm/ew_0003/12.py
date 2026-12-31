import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

# Function to compute the Gelu of a tensor
def gelu(x):
    return x * 0.5 * (1.0 + torch.tanh(x / 0.7071067811865476))

# Custom Gelu function using triton
@triton.jit
def gelu_func(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, gelu(x), mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_func[grid](x, out, n, BLOCK_SIZE=1024)
    return out

# Reference function implementation
def ref(x):
    x = torch.minimum(x, torch.abs(torch.nn.functional.gelu(x)))
    return x

# Example usage
x = torch.randn(512, 512).cuda()
y_ref = ref(x)
y_solution = solution(x)
print(torch.allclose(y_ref, y_solution))
