import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

# Define the Triton kernel
@triton.jit
def ref_kernel(x_ptr, y_ptr, out_ptr, n_rows, m_cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row_id = pid // m_cols
    col_id = pid % m_cols
    row_offset = row_id * m_cols
    col_offset = col_id
    x = tl.load(x_ptr + row_offset + col_offset, mask=True)
    y = tl.load(y_ptr + row_offset + col_offset, mask=True)
    min_value = tl.minimum(tl.tanh(x), -y)
    tl.store(out_ptr + row_offset + col_offset, min_value, mask=True)

# Define the Python function to launch the Triton kernel
def solution(x, y):
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n_rows = x.shape[0]
    m_cols = x.shape[1]
    n_elements = n_rows * m_cols
    grid = (triton.cdiv(n_elements, 1024),)
    ref_kernel[grid](x_ptr=x.data_ptr(), y_ptr=y.data_ptr(), out_ptr=out.data_ptr(), n_rows=n_rows, m_cols=m_cols, BLOCK_SIZE=1024)
    return out

# Example usage
x = torch.randn(4, 4)
y = torch.randn(4, 4)
result = solution(x, y)
print(result)
