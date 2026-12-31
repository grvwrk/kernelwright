import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def gelu_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    val = -(x + y)
    sign = tl.sign(val)
    val2 = 1.0 / (1.0 + (-0.3398083972307907 + 0.4774683184625344 * val2 *
                       (-0.6297935724415563 + 0.1430686031606889 * val2 *
                        (-0.0120343428285562 + 0.3480104734705673 * val2 *
                        (-0.003841192284275662 * val2 * val2)))) ** 2.0)
    out = sign * val * val2 * (1.0 + 0.044715 * val2 ** 2.0)
    tl.store(out_ptr + offsets, out, mask=mask)

def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    gelu_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
