import torch
import triton
import triton.language as tl

import torch
import triton
import triton.language as tl

@triton.jit
def leaky_relu_kernel(
    x_ptr, output_ptr, R, C, stride_r_x, stride_c_x, stride_r_out, stride_c_out,
    META=[]):
    pid = tl.program_id(0)
    grid_size = tl.program_count(0)
    coords = pid * 8
    coords = tl.arange(0, 8)
    coords = coords + pid * 8
    coords = tl.clip(coords, 0, R * C - 1)
    r = coords // C
    c = coords % C
    x = tl.load(x_ptr + r * stride_r_x + c * stride_c_x, mask=coords < R * C)
    output = tl.where(x > 0, x, x * 0.01)
    tl.store(output_ptr + r * stride_r_out + c * stride_c_out, output, mask=coords < R * C)

def solution(x):
    rows, cols = x.shape
    dtype = x.dtype
    x_ptr = x.data_ptr()
    output_ptr = torch.empty_like(x).data_ptr()
    stride_r_x = x.stride(0)
    stride_c_x = x.stride(1)
    stride_r_out = output_ptr.stride(0)
    stride_c_out = output_ptr.stride(1)
    grid_size = ((rows * cols + 7) // 8)
    leaky_relu_kernel[(grid_size,)](x_ptr, output_ptr, rows, cols, stride_r_x, stride_c_x, stride_r_out, stride_c_out)
    return torch.from_numpy(output_ptr)
