import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def relu_kernel(
    X,
    X_out,
    rows: tl.constexpr,
    cols: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    if row < rows and col < cols:
        x = X[row, col]
        X_out[row, col] = tl.max(0.0, x)

def solution(x):
    rows, cols = x.shape
    X = tl.tensor(x, dtype=tl.float32, device='cuda')
    X_out = tl.tensor(x, dtype=tl.float32, device='cuda')
    grid = (triton.cdiv(rows, 32), triton.cdiv(cols, 32))
    relu_kernel[grid](X, X_out, rows, cols)
    return X_out.to('cpu').numpy()

# Example usage:
# x = torch.randn(10, 10, device='cuda')
# result = solution(x)
