"""Decode 阶段三档消融对比压测：
1. PyTorch Baseline (原版分页读写 + Eager)
2. + Triton Fused Ops (Triton PagedDecodeAttention + Add+RMSNorm + SiLU+Mul)
3. + CUDA Graph (Triton 融合算子 + 静态图录制重放)
"""

import torch

from nanovllm.block_manager import BlockManager, PagedKVCache
from nanovllm.engine import Engine, load_model
from nanovllm.model_runner import DecodeGraphRunner, decode_batch, prefill_batch


def _bench_cuda(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


@torch.inference_mode()
def main():
    model, tokenizer = load_model()
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__}")

    # 1. 端到端 Engine + CUDA Graph 正确性与物理块零泄漏验证
    engine = Engine(model, tokenizer, max_running=2, num_blocks=64, block_size=16, use_cuda_graph=True)
    a = engine.add_request("The capital of France is", max_new_tokens=4)
    b = engine.add_request("In Europe, the capital city of Germany is", max_new_tokens=4)
    for _ in range(5):
        engine.step()
    assert len(engine.block_manager.free_blocks) == 64, "存在物理块泄漏！"
    print("Engine + CUDA Graph 端到端校验通过：")
    print("  请求 a:", tokenizer.decode(engine.requests[a]["ids"][0], skip_special_tokens=True))
    print("  请求 b:", tokenizer.decode(engine.requests[b]["ids"][0], skip_special_tokens=True))

    # 2. 三档消融对比：B = 1, 2, 4, 8 (上下文长度 ctx = 128)
    ctx = 128
    batch_sizes = (1, 2, 4, 8)
    max_blocks = 16  # 16 * 16 = 256 tokens capacity per request
    num_blocks = max(batch_sizes) * max_blocks
    block_size = 16

    cache = PagedKVCache(
        num_layers=len(model.model.layers),
        num_blocks=num_blocks,
        block_size=block_size,
        num_kv_heads=model.config.num_key_value_heads,
        head_dim=model.model.layers[0].self_attn.head_dim,
        device=model.device,
        dtype=model.dtype,
    )
    # 在写入真实请求 KV 之前预录所有 Batch 档位的 CUDA Graph
    graph_runner = DecodeGraphRunner(model, cache, max_num_blocks=max_blocks, capture_batch_sizes=batch_sizes)

    print(f"\n{'Batch':>5s} | {'PyTorch(ms)':>11s} | {'+Triton(ms)':>11s} | {'+CUDAGraph(ms)':>14s} | {'总加速比':>8s} | {'吞吐变化 (tok/s)':>22s}")
    print("-" * 86)

    for B in batch_sizes:
        bm = BlockManager(num_blocks=num_blocks, block_size=block_size)
        rids = list(range(B))
        prompt = torch.full((1, B * ctx), 100, dtype=torch.long, device=model.device)
        prefill_batch(model, prompt, rids, [ctx] * B, cache, bm, use_fusion=True)

        tok = torch.full((B, 1), 100, dtype=torch.long, device=model.device)
        pos = [ctx] * B

        # 逐档校验三者 Top-1 预测完全一致
        ref_logits = decode_batch(model, tok, rids, pos, cache, bm, use_fusion=False)
        tri_logits = decode_batch(model, tok, rids, pos, cache, bm, use_fusion=True)
        cg_logits = graph_runner.run(tok, rids, pos, bm)
        assert ref_logits[:, -1].argmax(-1).equal(tri_logits[:, -1].argmax(-1)), f"Triton mismatch at B={B}"
        assert ref_logits[:, -1].argmax(-1).equal(cg_logits[:, -1].argmax(-1)), f"CUDAGraph mismatch at B={B}"

        t_base = _bench_cuda(lambda: decode_batch(model, tok, rids, pos, cache, bm, use_fusion=False), warmup=5, iters=20)
        t_tri = _bench_cuda(lambda: decode_batch(model, tok, rids, pos, cache, bm, use_fusion=True), warmup=5, iters=30)
        t_cg = _bench_cuda(lambda: graph_runner.run(tok, rids, pos, bm), warmup=10, iters=60)

        tps_base = B / (t_base / 1000.0)
        tps_cg = B / (t_cg / 1000.0)
        print(
            f"{B:5d} | {t_base:11.2f} | {t_tri:11.2f} | {t_cg:14.2f} | "
            f"{t_base / t_cg:7.2f}x | {tps_base:7.1f} -> {tps_cg:7.1f} tok/s"
        )


if __name__ == "__main__":
    main()
