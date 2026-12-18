# liteLLMEngine

从零实现的轻量级大模型推理引擎（基于 `Qwen3-0.6B`），完整覆盖 **PagedKVCache 分页显存管理**、**1D Ragged 无 Padding 变长 Prefill**、**变长多请求 Batched Decode**、**Triton 自定义融合算子（PagedDecodeAttention / Add+RMSNorm / SiLU+Mul）**、**CUDA Graph 分档录制重放**、**向量化 Gumbel-Max 采样器** 以及 **Megatron 式张量并行（TP）与集合通信剖析工具**。

---

## 核心性能实测（消融对比）

测试环境：`NVIDIA GeForce RTX 3050 Ti Laptop GPU (4GB)` | `PyTorch 2.5.1` | `Qwen/Qwen3-0.6B (BF16)` | `block_size=16`

### 1. 端到端 28 层 Decode 延迟与吞吐对比（`ctx=128`）

> 三档实现 Top-1 预测结果 100% 逐项对齐，请求结束后物理块零泄漏。复现命令：`python benchmarks/bench_decode_opt.py`

| Batch Size | PyTorch Baseline (ms) | + Triton 融合算子 (ms) | + CUDA Graph (ms) | 总加速比 | Decode 吞吐量 (tok/s) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`B = 1`** | `118.22` | `77.96` *(1.52×)* | **`11.23`** | **`10.53×`** | `8.5 -> 89.1 tok/s` |
| **`B = 2`** | `137.29` | `86.29` *(1.59×)* | **`10.91`** | **`12.59×`** | `14.6 -> 183.4 tok/s` |
| **`B = 4`** | `176.61` | `72.56` *(2.43×)* | **`12.77`** | **`13.83×`** | `22.6 -> 313.3 tok/s` |
| **`B = 8`** | `266.56` | `88.72` *(3.00×)* | **`12.79`** | **`20.84×`** | **`30.0 -> 625.4 tok/s`** |

- **`B = 1` 单步延迟 `11.23 ms`**：对应 `1.2 GB` 模型权重的有效显存访存带宽约 **`107 GB/s`**，已逼近 RTX 3050 Ti 笔记本显卡的实际显存带宽上限。

### 2. 单算子微基准：Triton `PagedDecodeAttention`

- 负载：`B = 8` 条混合变长序列（`ctx = 16 ~ 401`），`16` Q Heads / `8` KV Heads（GQA），`head_dim = 128`，`BF16`
- **PyTorch 原版**：`5.7416 ms` → **Triton `paged_decode_attention`**：**`0.1756 ms`**（**`32.70×` 加速**，与原版最大绝对误差 `1.22e-4`）

### 3. 张量并行（TP=2）数值对齐验证

- 基于 `torch.distributed` 实现 `ColumnParallel`（`QKV / GateUp`）与 `RowParallel`（`O / Down`）切分，每层固定触发 2 次 `AllReduce`（28 层共 `56` 次）
- `TP = 2` 与单卡原生模型 Logits 余弦相似度：**`0.999862`**，预测 Token 完全一致

---

## 核心特性

- **分页 KV 缓存与静态页表预处理（`nanovllm/block_manager.py`）**
  - 五维物理缓存池 `[num_layers, num_blocks, block_size, num_kv_heads, head_dim]`；
  - `BlockManager.prepare_decode_metadata` 在进入模型前一次性构造 `slot_mapping`、`block_tables`、`context_lens` 三张 GPU 张量，28 层直接复用；`PagedKVCache.write_slots` 通过零拷贝 `.view` 批量写入。
- **1D Ragged 无 Padding Prefill & Batched Decode（`nanovllm/attention.py`, `nanovllm/model_runner.py`）**
  - 不同长度提示词沿序列维首尾拼接为 `[1, total_tokens]`，0% Padding 浪费，支持独立 RoPE 位置编码、下三角因果掩码以及 `lm_head` 末位切片优化；
  - 完全脱离 HuggingFace `DynamicCache`。
- **Triton 自定义融合算子（`nanovllm/fused_ops.py`）**
  - `_paged_decode_attention_kernel`：页表直接分块寻址 + Online Softmax 单遍归约 + 原生 GQA 零拷贝；
  - `_add_rms_norm_kernel` & `_silu_mul_kernel`：残差加与 RMSNorm 融合、SwiGLU 门控激活融合。
- **CUDA Graph 分档录制重放（`nanovllm/model_runner.py`, `nanovllm/engine.py`）**
  - `DecodeGraphRunner` 共享 `torch.cuda.graph_pool_handle()` 显存池，消除小模型 Decode 的 CPU Kernel Launch 瓶颈。
- **向量化采样器（`nanovllm/sampler.py`）**
  - 支持同一 Batch 内各请求独立 `temperature` 配置，融合贪心解码与 Gumbel-Max 随机采样。

---

## 项目结构

```text
nano-vllm/
├── nanovllm/                   # 核心推理引擎包
│   ├── __init__.py
│   ├── engine.py               # 连续批处理调度引擎（默认开启 CUDA Graph）
│   ├── model_runner.py         # Prefill / Decode 前向执行器与 DecodeGraphRunner
│   ├── attention.py            # 1D Ragged Prefill 与 Batched Decode 注意力层
│   ├── block_manager.py        # 物理块页表管理与五维 PagedKVCache
│   ├── fused_ops.py            # Triton 算子（PagedDecodeAttention / Add+RMSNorm / SiLU+Mul）
│   └── sampler.py              # 向量化 Gumbel-Max 采样器
├── benchmarks/                 # 性能压测与剖析脚本
│   ├── bench_decode_opt.py     # Decode 三档消融对比（PyTorch vs Triton vs CUDA Graph）
│   ├── bench_fusion.py         # 算子融合延迟对比测试
│   └── bench_vllm_comm.py      # vLLM 多卡 TP 集合通信微基准与 GPU Trace 自动解析
├── examples/                   # 独立运行示例
│   ├── generate.py             # 无 KV Cache 自回归基线对照
│   └── tp.py                   # Megatron 式 TP=2 张量并行与 AllReduce 对齐验证
├── tests/                      # 单元测试
│   └── test_paged_cache.py     # 分页 KV 缓存读写一致性测试
└── pyproject.toml
```

---

## 快速开始

```bash
# 1. 可编辑模式安装
pip install -e . --no-deps

# 2. 运行端到端推理引擎（内置 Triton 融合算子 + CUDA Graph）
python nanovllm/engine.py

# 3. 复现三档 Decode 消融性能对比表
python benchmarks/bench_decode_opt.py

# 4. 运行张量并行 TP=2 与 AllReduce 数值对齐示例
python examples/tp.py

# 5. 运行分页缓存单元测试
python tests/test_paged_cache.py
```
