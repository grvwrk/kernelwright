import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def sigmoid_silu_relu_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    
    # Perform Silu activation
    silu = tl.nn.functional.silu(y)
    
    # Perform ReLU activation
    relu = tl.nn.functional.relu(silu)
    
    # Compute the inner product and apply sigmoid
    inner_product = tl.sum(x * relu, axis=1)
    sigmoid_result = tl.sigmoid(inner_product)
    
    tl.store(out_ptr + offsets, sigmoid_result, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    sigmoid_silu_relu_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
