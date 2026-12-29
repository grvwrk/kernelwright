import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def leaky_relu_kernel(
    x_ptr, output_ptr, n_elements, 
    BLOCK_SIZE: tl.constexpr, 
    LEAKY_ALPHA: tl.constexpr
):
    pid = tl.program_id(0)
    grid_size = tl.cdiv(n_elements, BLOCK_SIZE)
    coords = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    coords = coords[coords < n_elements]
    x = tl.load(x_ptr + coords)
    output = tl.where(x >= 0.0, x, x * LEAKY_ALPHA)
    tl.store(output_ptr + coords, output)

def solution(x, leaky_alpha=0.01):
    rows, cols = x.shape
    n_elements = rows * cols
    output = torch.zeros_like(x, device=x.device)
    BLOCK_SIZE = 256
    leaky_relu_kernel[grid_size=(tl.cdiv(n_elements, BLOCK_SIZE), 1), block_size=(BLOCK_SIZE, 1)](
        x, output, n_elements, BLOCK_SIZE=BLOCK_SIZE, LEAKY_ALPHA=leaky_alpha
    )
    return output
