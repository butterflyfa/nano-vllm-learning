import os
import torch
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from transformers import AutoTokenizer, AutoModelForCausalLM
from nanovllm.attention import apply_rope, prefill_attention

def tp_all_reduce(x, backend, comm_stats):
    """
    x:输入
    backend:字符串，通信通道的名字
    comm_stats:python字典，用于最后整理一共触发多少次通信和传输了多少数据
    """
    comm_stats["count"] += 1
    comm_stats["bytes"] += x.numel() * x.element_size()

    if backend == "nccl":
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
        return x

    cpu_buf = x.cpu()
    dist.all_reduce(cpu_buf, op=dist.ReduceOp.SUM)
    return cpu_buf.to(x.device)

def col_parallel_linear(x, linear, rank, world_size):
    w_shard = linear.weight.data.chunk(world_size, dim=0)[rank]
    return F.linear(x, w_shard)

def row_parallel_linear(x, linear, rank, world_size, backend, comm_stats):
    w_shard = linear.weight.data.chunk(world_size, dim=1)[rank]
    partial_out = F.linear(x, w_shard)
    return tp_all_reduce(partial_out, backend, comm_stats)

@torch.inference_mode()
def tp_forward(model, input_ids, rank, world_size, backend):
    comm_stats = {"count": 0, "bytes": 0}
    seq_len = input_ids.shape[1]
    hidden_states = model.model.embed_tokens(input_ids)
    position_ids = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0)
    cos, sin = model.model.rotary_emb(hidden_states, position_ids)

    for layer in model.model.layers:
        attn = layer.self_attn
        head_dim = attn.head_dim

        residual = hidden_states
        h = layer.input_layernorm(hidden_states)
        q = col_parallel_linear(h, attn.q_proj, rank, world_size).reshape(1, seq_len, -1, head_dim)
        k = col_parallel_linear(h, attn.k_proj, rank, world_size).reshape(1, seq_len, -1, head_dim)
        v = col_parallel_linear(h, attn.v_proj, rank, world_size).reshape(1, seq_len, -1, head_dim)

        q, k = apply_rope(attn.q_norm(q), attn.k_norm(k), cos, sin)
        attn_out = prefill_attention(q[0], k[0], v[0]).reshape(1, seq_len, -1)

        # 触发了一次AllReduce
        attn_out = row_parallel_linear(attn_out, attn.o_proj, rank, world_size, backend, comm_stats)
        hidden_states = residual + attn_out

        residual = hidden_states
        h = layer.post_attention_layernorm(hidden_states)

        gate = col_parallel_linear(h, layer.mlp.gate_proj, rank, world_size)
        up = col_parallel_linear(h, layer.mlp.up_proj, rank, world_size)
        act = F.silu(gate) * up

        # 触发一次Allreduce
        mlp_out = row_parallel_linear(act, layer.mlp.down_proj, rank, world_size, backend, comm_stats)
        hidden_states = residual + mlp_out
    hidden_states = model.model.norm(hidden_states)
    logits = model.lm_head(hidden_states[:, -1:, :])
    return logits, comm_stats

def worker(rank, world_size):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29505"
    os.environ["USE_LIBUV"] = "0"  # 兼容 Windows PyTorch Gloo 初始化

    use_multi_gpu = dist.is_nccl_available() and torch.cuda.device_count() >= world_size
    backend = "nccl" if use_multi_gpu else "gloo"
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

    device = f"cuda:{rank}" if use_multi_gpu else ("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if "cuda" in device else torch.float32

    model_id = "Qwen/Qwen3-0.6B"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()

    inputs = tokenizer("The capital of France is", return_tensors="pt").to(device)
    tp_logits, stats = tp_forward(model, inputs.input_ids, rank, world_size, backend)

    if rank == 0:
        with torch.inference_mode():
            ref_logits = model(**inputs, use_cache=False).logits[:, -1:, :]
        cos_sim = F.cosine_similarity(tp_logits.flatten().float(), ref_logits.flatten().float(), dim=0).item()
        pred_token = tokenizer.decode([tp_logits.argmax(dim=-1).item()])
        print(f"[TP={world_size} | backend={backend}] 预测下一个词: {pred_token!r}")
        print(f"与单卡原生模型 Logits 余弦相似度: {cos_sim:.6f}")
        print(f"单步共触发 AllReduce 次数: {stats['count']} 次 (28层 × 2), 累计单卡发送数据量: {stats['bytes'] / 1024:.1f} KB")
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, args=(2,), nprocs=2, join=True)