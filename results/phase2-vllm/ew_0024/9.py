import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

# Define the kernel for reference function
@triton.jit
def reference_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    # Implement the reference function logic
    # Step 1: x + y
    temp = x + y
    # Step 2: -(x + y)
    temp = -temp
    # Step 3: torch.nn.functional.gelu(temp)
    temp = tl.sigmoid(temp * 0.5) * (2.0 * temp * tl.log2(tl.exp(temp))
    # Step 4: torch.nn.functional.gelu(temp)
    out = tl.sigmoid(temp * 0.5) * (2.0 * temp * tl.log2(tl.exp(temp)))
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    reference_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out

# Example usage
x = torch.randn(1024, 1024, dtype=torch.float32, device=torch.device('cuda'))
y = torch.randn(1024, 1024, dtype=torch.float32, device=torch.device('cuda'))
output = solution(x, y)
print(output)
