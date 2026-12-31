import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)

    # Implement GELU here
    x_0 = x.unsqueeze(-1)
    y_0 = x_0 * 0.5 * (1.0 + torch.tanh(0.7978841661415929 * x_0 + 1.0 / 3.0))
    x_1 = x_0 * 0.5 * (1.0 + torch.tanh(0.7978841661415929 * x_0 + 1.0 / 3.0))
    y_1 = x_1 * 0.044715 * x_1
    y_2 = x_1 * 0.5 * (1.0 + torch.tanh(0.7978841661415929 * x_0 + 0.0/3.0))
    y_3 = x_1 * 0.5 * (1.0 + torch.tanh(0.7978841661415929 * x_0 + 0.0/3.0))

    y_4 = x_1 * 0.5 * (1.0 + torch.tanh(0.7978841661415929 * x_0 - 2.0/3.0))
    y_5 = x_1 * 0.5 * (1.0 + torch.tanh(0.7978841661415929 * x_0 + 2.0/3.0))
    y_6 = x_1 * 0.5 * (1.0 + torch.tanh(0.7978841661415929 * x_0 - 3.0/3.0))
    y_7 = x_1 * 0.5 * (1.0 + torch.tanh(0.7978841661415929 * x_0 + 3.0/3.0))

    y_8 = x_1 * 0.5 * (1.0 + torch.tanh(0.7978841661415929 * x_0 - 4.0/3.0))
    y_9 = x_1 * 0.5 * (1.0 + torch.tanh(0.7978841661415929 * x_0 + 4.0/3.0))
    y_10 = x_1 * 0.5 * (1.0 + torch.tanh(0.7978841661415929 * x_0 - 5.0/3.0))
    y_11 = x_1 * 0.5 * (1.0 + torch.tanh(0.7978841661415929 * x_0 + 5.0/3.0))

    y_12 = x_1 * 0.5 * (1.0 + torch.tanh(0.7978841661415929 * x_0 - 6.0/3.0))
    y_13 = x_1 * 0.5 * (1.0 + torch.tanh(0.7978841661415929 * x_0 + 6.0/3.0))
    y_14 = x_1 * 0.5 * (1.0 + torch.tanh(0.7978841661415929 * x_0 - 7.0/3.0))
    y_15 = x_1 * 0.5 * (1.0 + torch.tanh(0.7978841661415929 * x_0 + 7.0/3.0))

    y = y_0 + y_1 + y_2 + y_3 + y_4 + y_5 + y_6 + y_7 + y_8 + y_9 + y_10 + y_11 + y_12 + y_13 + y_14 + y_15

    tl.store(out_ptr + offsets, y, mask=mask)

def solution(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, out, n, BLOCK_SIZE=1024)
    return out
