import torch
import math

from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.profiler import profile, ProfilerActivity
from nanovllm.block_manager import BlockManager, PagedKVCache
from nanovllm.model_runner import DecodeGraphRunner, decode_batch, prefill_batch
from nanovllm.sampler import Sampler

def load_model(model_id="Qwen/Qwen3-0.6B"):

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
    return model, tokenizer


class Engine:
    """支持 Continuous Batching 与 PagedKVCache 的轻量级推理调度引擎。"""

    def __init__(self, model, tokenizer, max_running=2, num_blocks=64, block_size=16, use_cuda_graph=True):
        if max_running < 1:
            raise ValueError("max_running 至少为 1")

        self.model = model
        self.tokenizer = tokenizer
        self.sampler = Sampler()
        self.max_running = max_running

        self.requests = {}  # {request_id: 请求状态字典}
        self.next_request_id = 0
        self.waiting = []   # 等待调度的请求 ID 队列
        self.running = []   # 当前并发执行中的请求 ID 列表

        self.block_manager = BlockManager(num_blocks, block_size)
        first_attn = model.model.layers[0].self_attn
        self.paged_cache = PagedKVCache(
            num_layers=len(model.model.layers),
            num_blocks=num_blocks,
            block_size=block_size,
            num_kv_heads=model.config.num_key_value_heads,
            head_dim=first_attn.head_dim,
            device=model.device,
            dtype=first_attn.k_proj.weight.dtype,
        )

        self.graph_runner = None
        if use_cuda_graph and model.device.type == "cuda":
            capture_sizes = tuple(range(1, min(max_running, 8) + 1))
            self.graph_runner = DecodeGraphRunner(
                model=model,
                cache=self.paged_cache,
                max_num_blocks=num_blocks,
                capture_batch_sizes=capture_sizes,
            )

    def add_request(self, text, max_new_tokens, temperature = 0.0):
        temperature = float(temperature)
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature 必须是大于等于 0 的有限数")
    
        request_id = self.next_request_id
        self.next_request_id += 1

        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        self.requests[request_id] = {
            "ids": inputs.input_ids,          # [1, seq_len]，包含提示词与后续生成的 token
            "max_new_tokens": max_new_tokens,
            "generated_tokens": 0,            # 已生成的续写 token 数（用于停止条件判断）
            "cached_tokens": 0,               # 已写入 PagedKVCache 的 token 数（用于计算 position）
            "temperature" : temperature,
        }
        if max_new_tokens > 0:
            self.waiting.append(request_id)
        return request_id

    @torch.inference_mode()
    def step(self):
        """推进一轮调度与推理：准入 -> Prefill / Decode 分流执行 -> 完成回收。"""
        while self.waiting and len(self.running) < self.max_running:
            request_id = self.waiting.pop(0)
            self.running.append(request_id)

        update = {}
        eos = self.model.generation_config.eos_token_id
        stop_ids = {eos} if isinstance(eos, int) else set(eos or [])

        prefill_ids = []
        decode_ids = []
        for request_id in self.running:
            req = self.requests[request_id]
            if req["generated_tokens"] >= req["max_new_tokens"] or req.get("finished", False):
                continue

            if req["cached_tokens"] == 0:
                prefill_ids.append(request_id)
            else:
                decode_ids.append(request_id)

        # ----------------- 1. Prefill 阶段 ------------------
        if prefill_ids:
            prompts = []
            seq_lens = []
            for request_id in prefill_ids:
                ids = self.requests[request_id]["ids"]
                prompts.append(ids)
                seq_lens.append(ids.shape[1])

            input_ids = torch.cat(prompts, dim = 1)

            with torch.profiler.record_function("model_prefill"):
                logits = prefill_batch(
                 model=self.model,
                 input_ids=input_ids,
                 request_ids=prefill_ids,
                 seq_lens=seq_lens,
                 cache=self.paged_cache,
                 block_manager=self.block_manager,
             )

            temperatures = torch.tensor(
                [self.requests[request_id]["temperature"] for request_id in prefill_ids],
                dtype = torch.float32,
                device=logits.device,
            )
            next_ids = self.sampler(logits[:, -1, :], temperatures)  # [B, 1]

            for row, (request_id ,prompt_len) in enumerate(zip(prefill_ids, seq_lens)):
                req = self.requests[request_id]
                req["cached_tokens"] = prompt_len
                next_id = next_ids[row : row + 1]
                token_id = next_id.item()
                req["ids"] = torch.cat([req["ids"], next_id], dim=1)
                req["generated_tokens"] += 1
                req["finished"] = token_id in stop_ids
                update[request_id] = token_id


        # ----------------- 2. Decode 阶段 ------------------
        if decode_ids:
            tokens = []
            positions = []
            for request_id in decode_ids:
                req = self.requests[request_id]
                tokens.append(req["ids"][:, -1:])       # 取最新待编码的 1 个 token，保持 [1, 1]
                positions.append(req["cached_tokens"])  # 当前 token 在整条序列中的下标位置

            input_ids = torch.cat(tokens, dim=0)        # [B, 1]，不同长度的请求合并为一个 Batch

            with torch.profiler.record_function("model_decode"):
                if self.graph_runner is not None:
                    logits = self.graph_runner.run(
                        input_ids=input_ids,
                        request_ids=decode_ids,
                        positions=positions,
                        block_manager=self.block_manager,
                    )
                else:
                    logits = decode_batch(
                        model=self.model,
                        input_ids=input_ids,
                        request_ids=decode_ids,
                        positions=positions,
                        cache=self.paged_cache,
                        block_manager=self.block_manager,
                    )
            temperatures = torch.tensor(
            [self.requests[request_id]["temperature"] for request_id in decode_ids],
            dtype=torch.float32,
            device=logits.device,
        )
            next_ids = self.sampler(logits[:, -1, :], temperatures)

            for row, request_id in enumerate(decode_ids):
                req = self.requests[request_id]
                next_id = next_ids[row : row + 1]
                token_id = next_id.item()

                req["ids"] = torch.cat([req["ids"], next_id], dim=1)
                req["cached_tokens"] += 1
                req["generated_tokens"] += 1
                req["finished"] = token_id in stop_ids
                update[request_id] = token_id

        # ----------------- 3. Postprocess 回收阶段 ------------------
        still_running = []
        for request_id in self.running:
            req = self.requests[request_id]
            reached_limit = req["generated_tokens"] >= req["max_new_tokens"]
            if not reached_limit and not req.get("finished", False):
                still_running.append(request_id)
            else:
                self.block_manager.release(request_id)

        self.running = still_running
        return update


if __name__ == "__main__":
    model, tokenizer = load_model()
    engine = Engine(model, tokenizer)
    a = engine.add_request("what is your name", max_new_tokens=6)
    b = engine.add_request("In Europe, the capital city of Germany is", max_new_tokens=4)

    def show_input(module, args, kwargs):
        print("  Prefill 模型输入形状：", tuple(kwargs["input_ids"].shape))

    hook = model.register_forward_pre_hook(show_input, with_kwargs=True)

    for step_num in range(1, 6):
        print(f"第 {step_num} 轮")
        updates = engine.step()
        print("  本轮输出：", updates)

    hook.remove()
    print("请求 a 生成结果：", tokenizer.decode(engine.requests[a]["ids"][0], skip_special_tokens=True))
    print("请求 b 生成结果：", tokenizer.decode(engine.requests[b]["ids"][0], skip_special_tokens=True))
    print("结束后空闲物理块数：", len(engine.block_manager.free_blocks))
