import torch
import triton
import triton.language as tl
from torch.profiler import profile, ProfilerActivity, record_function

@triton.jit
def _silu_mul_kernel(gate_ptr, up_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    gate = tl.load(gate_ptr + offsets, mask=mask, other=0).to(tl.float32)
    up = tl.load(up_ptr + offsets, mask=mask, other=0).to(tl.float32)

    activated = (gate * tl.sigmoid(gate)).to(gate_ptr.dtype.element_ty)
    result = activated.to(tl.float32) * up
    tl.store(out_ptr + offsets, result, mask=mask)

def silu_mul(gate, up):
    out = torch.empty_like(gate)
    n_elements = gate.numel()

    block_size = 256
    grid = (triton.cdiv(n_elements, block_size), )

    _silu_mul_kernel[grid](gate, up, out, n_elements, BLOCK_SIZE=block_size)
    return out


@triton.jit
def _add_rms_norm_kernel(x_ptr, residual_ptr, weight_ptr, sum_ptr, norm_ptr,
                         width: tl.constexpr, eps: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    valid = cols < width
    offsets = row * width + cols
    x = tl.load(x_ptr + offsets, mask=valid, other=0).to(tl.float32)
    residual = tl.load(residual_ptr + offsets, mask=valid, other=0).to(tl.float32)
    weight = tl.load(weight_ptr + cols, mask=valid, other=0).to(tl.float32)
    # Match the two dtype conversions in Qwen3's eager forward.
    summed = (x + residual).to(x_ptr.dtype.element_ty)
    value = summed.to(tl.float32)
    variance = tl.sum(value * value, axis=0) / width
    normalized = (value * tl.rsqrt(variance + eps)).to(x_ptr.dtype.element_ty)
    tl.store(sum_ptr + offsets, summed, mask=valid)
    tl.store(norm_ptr + offsets, normalized.to(tl.float32) * weight, mask=valid)


def add_rms_norm(x, residual, weight, eps):
    """Return (residual sum, weighted RMS-normalized sum) for dense CUDA inputs."""
    if x.ndim == 0 or x.shape != residual.shape or weight.shape != (x.shape[-1],):
        raise ValueError("Expected matching input shapes and one weight per hidden column")
    if x.device != residual.device or x.device != weight.device or not x.is_cuda:
        raise ValueError("Expected all three tensors on the same CUDA device")
    if not (x.dtype == residual.dtype == weight.dtype):
        raise ValueError("Expected matching input and weight dtypes")
    if not all(t.is_contiguous() for t in (x, residual, weight)):
        raise ValueError("Expected contiguous tensors")
    width = x.shape[-1]
    if not 1 <= width <= 8192:
        raise ValueError("Supported hidden sizes are 1 through 8192")
    summed, normalized = torch.empty_like(x), torch.empty_like(x)
    if x.numel():
        with torch.cuda.device(x.device):
            _add_rms_norm_kernel[(x.numel() // width,)](
                x, residual, weight, summed, normalized, width, eps,
                BLOCK=triton.next_power_of_2(width),
            )
    return summed, normalized


if __name__ == "__main__":
    gate = torch.tensor([-2., -1., 0., 1., 2.], device="cuda")
    up = torch.tensor([1., 2., 3., 4., 5.], device="cuda")

    actual = silu_mul(gate, up)
    expected = torch.nn.functional.silu(gate) * up

    print("我的 Triton 算子：", actual)
    print("PyTorch 参考结果：", expected)
    torch.testing.assert_close(actual, expected)
    print("测试通过")


    gate = torch.randn(1, 1, 100000000, device="cuda", dtype=torch.bfloat16)
    up = torch.randn_like(gate)

    def original():
        return torch.nn.functional.silu(gate) * up

    def fused():
        return silu_mul(gate, up)

    # 先预热，让首次编译发生在采集之前
    for _ in range(30):
        original()
        fused()
    torch.cuda.synchronize()

    cases = [("original", original), ("fused", fused)]
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for i in range(100):
            for name, fn in cases:
                with record_function(name):
                    fn()
            cases.reverse()  # 每轮交换先后顺序
        torch.cuda.synchronize()

    print(prof.key_averages().table(sort_by="device_time_total", row_limit=12)) # 打印结果
