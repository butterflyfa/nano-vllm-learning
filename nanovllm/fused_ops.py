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

@triton.jit
def _paged_decode_attention_kernel(
    q_ptr, k_cache_ptr, v_cache_ptr,
    block_tables_ptr, context_lens_ptr, out_ptr,
    scale,
    stride_qb, stride_qh, stride_qd,
    stride_kb, stride_ks, stride_kh, stride_kd,
    stride_vb, stride_vs, stride_vh, stride_vd,
    stride_bt_b, stride_bt_m,
    stride_ob, stride_oh, stride_od,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    REPEATS: tl.constexpr,
):
    pid_b = tl.program_id(0)   # 第几条请求
    pid_h = tl.program_id(1)   # 第几个 Q 头
    kv_h = pid_h // REPEATS    # 原生 GQA 映射：多个 Q 头直接共享同一个 KV 头，零拷贝

    offs_d = tl.arange(0, HEAD_DIM)
    offs_s = tl.arange(0, BLOCK_SIZE)

    # 1. 加载当前词的 Q ([HEAD_DIM])，全程常驻高速寄存器
    q = tl.load(q_ptr + pid_b * stride_qb + pid_h * stride_qh + offs_d * stride_qd).to(tl.float32)

    # 2. 初始化 Online Softmax 状态
    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    ctx_len = tl.load(context_lens_ptr + pid_b)
    num_blocks = (ctx_len + BLOCK_SIZE - 1) // BLOCK_SIZE

    # 3. 沿逻辑块顺序查页表，直接从物理块读取 K/V 并增量更新 Softmax
    for blk_idx in range(0, num_blocks):
        phys_blk = tl.load(block_tables_ptr + pid_b * stride_bt_b + blk_idx * stride_bt_m).to(tl.int64)
        token_pos = blk_idx * BLOCK_SIZE + offs_s
        valid = token_pos < ctx_len

        k_ptrs = (
            k_cache_ptr
            + phys_blk * stride_kb
            + offs_s[:, None] * stride_ks
            + kv_h * stride_kh
            + offs_d[None, :] * stride_kd
        )
        v_ptrs = (
            v_cache_ptr
            + phys_blk * stride_vb
            + offs_s[:, None] * stride_vs
            + kv_h * stride_vh
            + offs_d[None, :] * stride_vd
        )
        k = tl.load(k_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)

        # 计算本块 [BLOCK_SIZE] 个词的缩放点积，越界槽位填 -inf
        qk = tl.sum(k * q[None, :], axis=1) * scale
        qk = tl.where(valid, qk, -float("inf"))

        # Online Softmax 核心 5 行增量更新
        m_new = tl.maximum(m_i, tl.max(qk, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    out = (acc / l_i).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + pid_b * stride_ob + pid_h * stride_oh + offs_d * stride_od, out)


def paged_decode_attention(query, key_cache_layer, value_cache_layer, block_tables, context_lens):
    """Triton 多请求分页 Decode Attention（原生 GQA + Online Softmax）。
    - query:             [B, num_q_heads, head_dim]
    - key_cache_layer:   [num_blocks, block_size, num_kv_heads, head_dim]
    - value_cache_layer: [num_blocks, block_size, num_kv_heads, head_dim]
    - block_tables:      [B, max_num_blocks] (int32)
    - context_lens:      [B] (int32)
    - 返回:              [B, num_q_heads, head_dim]
    """
    batch_size, num_q_heads, head_dim = query.shape
    _, block_size, num_kv_heads, _ = key_cache_layer.shape
    if num_q_heads % num_kv_heads != 0:
        raise ValueError("Q 头数必须是 KV 头数的整数倍")

    out = torch.empty_like(query)
    scale = head_dim ** -0.5
    grid = (batch_size, num_q_heads)

    with torch.cuda.device(query.device):
        _paged_decode_attention_kernel[grid](
            query, key_cache_layer, value_cache_layer,
            block_tables, context_lens, out,
            scale,
            query.stride(0), query.stride(1), query.stride(2),
            key_cache_layer.stride(0), key_cache_layer.stride(1), key_cache_layer.stride(2), key_cache_layer.stride(3),
            value_cache_layer.stride(0), value_cache_layer.stride(1), value_cache_layer.stride(2), value_cache_layer.stride(3),
            block_tables.stride(0), block_tables.stride(1),
            out.stride(0), out.stride(1), out.stride(2),
            HEAD_DIM=head_dim,
            BLOCK_SIZE=block_size,
            REPEATS=num_q_heads // num_kv_heads,
        )
    return out