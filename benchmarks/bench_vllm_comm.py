"""vLLM 稠密模型 TP 集合通信瓶颈探测脚本（支持单卡预检与多卡 Motivation 数据一键采集）。

用法示例：
1. 在单卡 3090 上做 0 成本预检（确认脚本、模型与 Profiler 链路无误）：
   python benchmarks/bench_vllm_comm.py --mode all --tp 1 --model Qwen/Qwen3-0.6B

2. 在租用的 4×4090 / 4×3090 多卡服务器上正式采集论文 Motivation 数据：
   nvidia-smi topo -m > results_topo.txt
   python benchmarks/bench_vllm_comm.py --mode all --tp 2 --model Qwen/Qwen3-8B
   python benchmarks/bench_vllm_comm.py --mode all --tp 4 --model Qwen/Qwen3-8B
"""

import argparse
import csv
import glob
import gzip
import json
import os
import time


def _parse_trace_comm_breakdown(trace_dir, existing_files):
    """解析本次新生成的 vLLM GPU Kernel Trace，统计通信算子与计算算子的真实 GPU 耗时占比。"""
    new_files = []
    for _ in range(10):
        current = set(glob.glob(os.path.join(trace_dir, "*.pt.trace.json*")))
        new_files = sorted(current - existing_files)
        if new_files:
            break
        time.sleep(0.3)
    if not new_files:
        return None

    target_file = new_files[0]
    opener = gzip.open if target_file.endswith(".gz") else open
    with opener(target_file, "rt", encoding="utf-8") as f:
        data = json.load(f)

    comm_us = 0.0
    comp_us = 0.0
    comm_keywords = ("nccl", "cross_device_reduce", "all_reduce", "allreduce")

    for ev in data.get("traceEvents", []):
        if ev.get("ph") != "X" or ev.get("cat") != "kernel":
            continue
        dur = float(ev.get("dur", 0.0))
        name_lower = ev.get("name", "").lower()
        if any(k in name_lower for k in comm_keywords):
            comm_us += dur
        else:
            comp_us += dur

    total_us = comm_us + comp_us
    if total_us <= 0:
        return None
    return {
        "trace_file": os.path.basename(target_file),
        "comm_ms": comm_us / 1000.0,
        "comp_ms": comp_us / 1000.0,
        "comm_pct": (comm_us / total_us) * 100.0,
    }


def _micro_worker(rank, world_size, port, out_csv):
    """多进程微基准 Worker：对比 vLLM 默认 AllReduce（含 CustomAllReduce）与纯 NCCL 的真实延迟。"""
    import torch
    import torch.distributed as dist
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        ensure_model_parallel_initialized,
        get_tp_group,
        init_distributed_environment,
    )

    torch.cuda.set_device(rank)
    init_method = f"tcp://127.0.0.1:{port}"
    init_distributed_environment(
        world_size=world_size,
        rank=rank,
        distributed_init_method=init_method,
        local_rank=rank,
        backend="nccl",
    )
    ensure_model_parallel_initialized(tensor_parallel_size=world_size, pipeline_parallel_size=1)
    tp_group = get_tp_group()

    # 检查 vLLM CustomAllReduce 是否在此拓扑下被自动禁用（铁证 1）
    ca_comm = getattr(tp_group.device_communicator, "ca_comm", None)
    ca_enabled = bool(ca_comm is not None and not getattr(ca_comm, "disabled", True))

    if rank == 0:
        print(f"\n========== [Micro-Benchmark] TP={world_size} ==========")
        print(f"GPU 型号: {torch.cuda.get_device_name(0)}")
        p2p_row = [
            f"0->{j}:{torch.cuda.can_device_access_peer(0, j)}"
            for j in range(world_size) if j != 0
        ]
        print(f"Rank 0 P2P 连通性: {', '.join(p2p_row) if p2p_row else '单卡模式'}")
        print(f"vLLM CustomAllReduce 激活状态: {'ENABLED (已启用)' if ca_enabled else 'DISABLED (已罢工，退回 NCCL!)'}")

    # 覆盖从单步 Decode (2KB) 到长序列 Prefill (16MB) 的典型激活张量大小，每轮连跑 56 次模拟 28 层模型
    sizes_kb = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
    calls_per_step = 56
    iters = 30
    rows = []

    for kb in sizes_kb:
        num_elems = (kb * 1024) // 2  # BF16 每个元素 2 字节
        x = torch.randn(num_elems, dtype=torch.bfloat16, device=f"cuda:{rank}")

        def run_vllm_ar():
            out = x
            for _ in range(calls_per_step):
                out = tp_group.all_reduce(out)
            return out

        def run_pure_nccl():
            for _ in range(calls_per_step):
                if world_size > 1:
                    dist.all_reduce(x, group=tp_group.device_group)
            return x

        # 预热
        for _ in range(5):
            run_vllm_ar()
            run_pure_nccl()
        torch.cuda.synchronize()

        def measure_us(fn):
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            for _ in range(iters):
                fn()
            end_ev.record()
            torch.cuda.synchronize()
            # 换算为单次 AllReduce 调用的平均耗时（微秒）
            return (start_ev.elapsed_time(end_ev) * 1000.0) / (iters * calls_per_step)

        vllm_us = measure_us(run_vllm_ar)
        nccl_us = measure_us(run_pure_nccl)
        # Ring AllReduce 理论算法有效带宽 (GB/s)
        algbw_gbs = (kb * 1024) / (vllm_us * 1e3) if vllm_us > 0 else 0.0

        if rank == 0:
            print(
                f"Size={kb:6d} KB | vLLM_AR={vllm_us:7.2f} us | Pure_NCCL={nccl_us:7.2f} us | "
                f"Speedup={nccl_us / max(vllm_us, 1e-6):.2f}x | AlgBW={algbw_gbs:6.2f} GB/s"
            )
            rows.append({
                "tp_size": world_size,
                "custom_ar_enabled": ca_enabled,
                "size_kb": kb,
                "vllm_ar_us": round(vllm_us, 3),
                "pure_nccl_us": round(nccl_us, 3),
                "speedup_vs_nccl": round(nccl_us / max(vllm_us, 1e-6), 3),
                "algbw_gbs": round(algbw_gbs, 3),
            })

    if rank == 0 and rows:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"[已保存微基准数据] -> {out_csv}")

    destroy_model_parallel()
    destroy_distributed_environment()


def run_micro_benchmark(tp_size, out_dir):
    import torch.multiprocessing as mp

    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, f"micro_allreduce_tp{tp_size}.csv")
    mp.spawn(_micro_worker, args=(tp_size, 29515, out_csv), nprocs=tp_size, join=True)


def run_e2e_benchmark(model_id, tp_size, out_dir):
    """端到端 vLLM 推理与 GPU Kernel 通信占比剖析（必须最先设置 VLLM_TORCH_PROFILER_DIR）。"""
    trace_dir = os.path.abspath(os.path.join(out_dir, f"traces_tp{tp_size}"))
    os.makedirs(trace_dir, exist_ok=True)
    os.environ["VLLM_TORCH_PROFILER_DIR"] = trace_dir

    from vllm import LLM, SamplingParams

    print(f"\n========== [E2E Breakdown] Model={model_id} | TP={tp_size} ==========")
    llm = LLM(
        model=model_id,
        tensor_parallel_size=tp_size,
        trust_remote_code=True,
        gpu_memory_utilization=0.85,
        max_model_len=4096,
    )

    # 构造两组典型负载：1. 不同长度的 Prefill；2. 不同并发 Batch 的 Decode
    workloads = [
        ("prefill_512", 1, 512, 1),
        ("prefill_2048", 1, 2048, 1),
        ("decode_bs1", 1, 64, 16),
        ("decode_bs8", 8, 64, 16),
        ("decode_bs32", 32, 64, 16),
    ]

    # 预热一次
    llm.generate(["Hello world"], SamplingParams(temperature=0.0, max_tokens=2), use_tqdm=False)

    rows = []
    for tag, batch_size, prompt_tokens, max_new_tokens in workloads:
        # 用固定 token ID 构造精确长度的输入，排除分词长度波动
        dummy_prompts = [{"prompt_token_ids": [100] * prompt_tokens} for _ in range(batch_size)]
        sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, ignore_eos=True)

        # 第 1 遍：纯净计时（不受 Profiler 开销干扰）
        t0 = time.perf_counter()
        llm.generate(dummy_prompts, sp, use_tqdm=False)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        # 第 2 遍：开启 Profiler 抓取 GPU 通信/计算算子真实时间占比
        before_traces = set(glob.glob(os.path.join(trace_dir, "*.pt.trace.json*")))
        llm.start_profile()
        llm.generate(dummy_prompts, sp, use_tqdm=False)
        llm.stop_profile()

        breakdown = _parse_trace_comm_breakdown(trace_dir, before_traces) or {
            "trace_file": "N/A",
            "comm_ms": 0.0,
            "comp_ms": 0.0,
            "comm_pct": 0.0,
        }
        print(
            f"{tag:14s} | Wall={wall_ms:8.2f} ms | GPU_Comm={breakdown['comm_ms']:7.2f} ms | "
            f"GPU_Comp={breakdown['comp_ms']:7.2f} ms | Comm_Ratio={breakdown['comm_pct']:5.1f}%"
        )
        rows.append({
            "model": model_id,
            "tp_size": tp_size,
            "workload": tag,
            "batch_size": batch_size,
            "prompt_tokens": prompt_tokens,
            "max_new_tokens": max_new_tokens,
            "wall_ms": round(wall_ms, 2),
            "gpu_comm_ms": round(breakdown["comm_ms"], 3),
            "gpu_comp_ms": round(breakdown["comp_ms"], 3),
            "gpu_comm_pct": round(breakdown["comm_pct"], 2),
            "trace_file": breakdown["trace_file"],
        })

    out_csv = os.path.join(out_dir, f"e2e_comm_breakdown_tp{tp_size}.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[已保存端到端通信占比数据] -> {out_csv}")
    print(f"[已保存 Perfetto 火焰图目录] -> {trace_dir}")


def main():
    parser = argparse.ArgumentParser(description="vLLM TP 集合通信瓶颈一键采集脚本")
    parser.add_argument("--mode", choices=["micro", "e2e", "all"], default="all")
    parser.add_argument("--tp", type=int, default=1, help="张量并行卡数 (1 / 2 / 4 / 8)")
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="端到端测试使用的稠密模型")
    parser.add_argument("--out-dir", default="benchmarks/comm_results", help="结果 CSV 与 Trace 输出目录")
    args = parser.parse_args()

    if args.mode in ("micro", "all"):
        run_micro_benchmark(args.tp, args.out_dir)
    if args.mode in ("e2e", "all"):
        run_e2e_benchmark(args.model, args.tp, args.out_dir)


if __name__ == "__main__":
    main()
