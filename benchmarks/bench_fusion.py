"""Paired BF16 eager-vs-Triton timings for Qwen3. All printed latencies are ms."""
import argparse
import statistics
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from nanovllm.block_manager import BlockManager, PagedKVCache
from nanovllm.fused_ops import add_rms_norm, silu_mul
from nanovllm.model_runner import decode_batch, prefill_batch


def measure(label, eager, fused, pairs, calls=1):
    samples = [[], []]
    functions = [eager, fused]
    for pair in range(4 + pairs):
        for index in ([0, 1] if pair % 2 == 0 else [1, 0]):
            fn = functions[index]
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(calls):
                fn()
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - start) * 1000 / calls
            if pair >= 4:
                samples[index].append(elapsed_ms)
    base, new = map(statistics.median, samples)
    wins = sum(b > n for b, n in zip(*samples))
    print(f"{label}: {base:.5f} -> {new:.5f} ms, "
          f"reduction={(1-new/base)*100:.2f}%, wins={wins}/{pairs}", flush=True)


def test_operators(layer, rows, pairs):
    norm = layer.post_attention_layernorm
    options = dict(device=norm.weight.device, dtype=norm.weight.dtype)
    gate = torch.randn(rows, layer.mlp.gate_proj.out_features, **options)
    up = torch.randn_like(gate)
    x = torch.randn(rows, norm.weight.numel(), **options)
    residual = torch.randn_like(x)

    def eager_norm():
        summed = residual + x
        return summed, norm(summed)

    def fused_norm():
        return add_rms_norm(x, residual, norm.weight, norm.variance_epsilon)

    def eager_silu():
        return F.silu(gate) * up

    def fused_silu():
        return silu_mul(gate, up)

    ref_sum, ref_norm = eager_norm()
    actual_sum, actual_norm = fused_norm()
    torch.testing.assert_close(actual_sum, ref_sum, rtol=0, atol=0)
    torch.testing.assert_close(actual_norm, ref_norm, rtol=0.016, atol=1e-5)
    torch.testing.assert_close(fused_silu(), eager_silu(), rtol=0.016, atol=1e-5)
    measure(f"SiLU+Mul rows={rows}", eager_silu, fused_silu, pairs, calls=64)
    measure(f"Add+RMSNorm rows={rows}", eager_norm, fused_norm, pairs, calls=64)


def check_logits(label, eager, fused):
    baseline, result = eager().float(), fused().float()
    if not (baseline.isfinite().all() and result.isfinite().all()):
        raise RuntimeError(f"{label}: non-finite logits")
    rel = (baseline - result).norm() / baseline.norm().clamp_min(1e-12)
    print(f"{label}: top1={baseline.argmax(-1).item()}/{result.argmax(-1).item()}, "
          f"relative_L2={rel.item():.6g}", flush=True)


def test_model(model, tokenizer, tokens, phase, pairs):
    # Replaying the same token position overwrites the same slots on every call.
    text = "Explain how a computer stores and retrieves information. "
    seed_ids = tokenizer(text, add_special_tokens=False).input_ids
    ids = (seed_ids * ((tokens + len(seed_ids) - 1) // len(seed_ids)))[:tokens]
    prompt = torch.tensor([ids], device=model.device)
    blocks = (tokens + 1 + 15) // 16
    manager = BlockManager(blocks, 16)
    manager.ensure_capacity(0, tokens + 1)
    cache = PagedKVCache(len(model.model.layers), blocks, 16, model.config.num_key_value_heads,
                         model.config.head_dim, model.device, model.dtype)

    def prefill(fuse):
        return prefill_batch(model, prompt, [0], [tokens], cache, manager, use_fusion=fuse)

    if phase == "decode":
        token = prefill(False).argmax(-1)

        def step(fuse):
            return decode_batch(model, token, [0], [tokens], cache, manager, use_fusion=fuse)
    else:
        step = prefill

    def eager():
        return step(False)

    def fused():
        return step(True)

    label = f"{phase} B=1 context={tokens}"
    check_logits(label, eager, fused)
    measure(label, eager, fused, pairs)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--pairs", type=int, default=16)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    torch.manual_seed(2026)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, local_files_only=True
    ).cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    for rows in (1, 128, 1024):
        test_operators(model.model.layers[0], rows, args.pairs)
    test_model(model, tokenizer, 64, "decode", args.pairs)
    for tokens in (128, 1024):
        test_model(model, tokenizer, tokens, "prefill", args.pairs)


if __name__ == "__main__":
    main()
