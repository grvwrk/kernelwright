import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_sigmoid_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)

    # Load Zener approximation parameters
    alpha = -0.7071067811865475
    zeta = 0.04472135954999580
    zeta_2 = zeta * zeta
    zeta_3 = zeta_2 * zeta
    zeta_4 = zeta_3 * zeta

    # Compute alpha * x^3
    alpha_x3 = alpha * x * x * x

    # Compute x * x * x * x
    x4 = x * x * x * x

    # Compute the cubic term
    cubic_term = alpha_x3 * zeta_2 + x4 * zeta_3

    # Compute the linear term
    linear_term = x4 * zeta_4

    # Compute the final result using the Zener approximation
    result = (1.0 / (1.0 + cubic_term + linear_term)) * (x + xlid_1 * cubic_term + xlid_2 * linear_term)

    # Store the result
    tl.store(out_ptr + offsets, result, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 512),)
    gelu_sigmoid_kernel[grid](x, out, n, BLOCK_SIZE=512)
    return out
