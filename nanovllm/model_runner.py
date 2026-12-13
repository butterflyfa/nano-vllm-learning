import torch
from nanovllm.attention import decode_attention_layer, prefill_attention_layer
from nanovllm.fused_ops import add_rms_norm, silu_mul

def _finish_layer(layer, residual, hidden_states, use_fusion):
    norm = layer.post_attention_layernorm
    if use_fusion and hidden_states.is_cuda:
        residual, hidden_states = add_rms_norm(
            hidden_states, residual, norm.weight, norm.variance_epsilon
        )
        mlp = layer.mlp
        gate = mlp.gate_proj(hidden_states)
        up = mlp.up_proj(hidden_states)
        hidden_states = mlp.down_proj(silu_mul(gate, up))
    else:
        residual = residual + hidden_states
        hidden_states = layer.mlp(norm(residual))
    return residual + hidden_states



@torch.inference_mode()
def decode_layer(model, hidden_states, layer_id, request_ids, positions, cache, block_manager, *, use_fusion=True,
                slot_mapping=None, block_tables=None, context_lens=None):
    """单层 Pre-Norm Transformer Decoder 前向传播
    结构 x = x + SelfAttn(RMSNorm(x)) -> x = x + SwiGLU_MLP(RMSNorm(x))
    - hidden_states: [B, 1, hidden_size]
    """
    layer = model.model.layers[layer_id]

    residual = hidden_states
    hidden_states = layer.input_layernorm(hidden_states)
    hidden_states = decode_attention_layer(
        model=model,
        hidden_states=hidden_states,
        layer_id=layer_id,
        request_ids=request_ids,
        positions=positions,
        cache=cache,
        block_manager=block_manager,
        slot_mapping=slot_mapping,
        block_tables=block_tables,
        context_lens=context_lens,
    )
    return _finish_layer(layer, residual, hidden_states, use_fusion)


@torch.inference_mode()
def _decode_forward_gpu(
    model, input_ids, positions, slot_mapping, block_tables, context_lens, cache, *, use_fusion=True
):
    """纯 GPU 静态图前向（无 Python 请求循环、无 CPU-GPU 拷贝），供普通调用与 CUDA Graph 录制共用。"""
    hidden_states = model.model.embed_tokens(input_ids)  # [B, 1, hidden_size]
    num_layers = len(model.model.layers)

    for layer_id in range(num_layers):
        hidden_states = decode_layer(
            model=model,
            hidden_states=hidden_states,
            layer_id=layer_id,
            request_ids=None,
            positions=positions,
            cache=cache,
            block_manager=None,
            use_fusion=use_fusion,
            slot_mapping=slot_mapping,
            block_tables=block_tables,
            context_lens=context_lens,
        )

    hidden_states = model.model.norm(hidden_states)
    return model.lm_head(hidden_states)  # [B, 1, vocab_size]


@torch.inference_mode()
def decode_batch(model, input_ids, request_ids, positions, cache, block_manager, *, use_fusion=True):
    """多请求批量解码一步：共享一次模型权重访存，同时推进 B 条不同长度的序列。
    - input_ids: [B, 1]（每条请求本轮待编码的最新 1 个 token）
    - 返回 logits: [B, 1, vocab_size]
    """
    if use_fusion and input_ids.is_cuda:
        slot_mapping, block_tables, context_lens = block_manager.prepare_decode_metadata(
            request_ids, positions, device=input_ids.device
        )
        positions_t = torch.tensor(positions, dtype=torch.long, device=input_ids.device)
        return _decode_forward_gpu(
            model, input_ids, positions_t, slot_mapping, block_tables, context_lens, cache, use_fusion=True
        )

    hidden_states = model.model.embed_tokens(input_ids)  # [B, 1, hidden_size]
    num_layers = len(model.model.layers)

    for layer_id in range(num_layers):
        hidden_states = decode_layer(
            model=model,
            hidden_states=hidden_states,
            layer_id=layer_id,
            request_ids=request_ids,
            positions=positions,
            cache=cache,
            block_manager=block_manager,
            use_fusion=use_fusion,
        )

    hidden_states = model.model.norm(hidden_states)
    logits = model.lm_head(hidden_states)  # [B, 1, vocab_size]
    return logits


class DecodeGraphRunner:
    """分档 CUDA Graph 录制与重放器：将 28 层 Decode 几百次 Kernel 启动压缩为 1 次 graph.replay()。"""

    def __init__(self, model, cache, max_num_blocks, capture_batch_sizes=(1, 2, 4, 8)):
        self.model = model
        self.cache = cache
        self.max_num_blocks = max_num_blocks
        self.device = model.device
        self.graphs = {}
        self.static_inputs = {}
        self.static_outputs = {}
        self._graph_pool = torch.cuda.graph_pool_handle()

        for batch_size in capture_batch_sizes:
            self.capture(batch_size)

    @torch.inference_mode()
    def capture(self, batch_size):
        """为指定 batch_size 分配固定显存地址 Buffer 并录制 28 层静态计算图。"""
        static_input_ids = torch.zeros((batch_size, 1), dtype=torch.long, device=self.device)
        static_positions = torch.zeros((batch_size,), dtype=torch.long, device=self.device)
        static_slot_mapping = torch.zeros((batch_size,), dtype=torch.long, device=self.device)
        static_block_tables = torch.zeros((batch_size, self.max_num_blocks), dtype=torch.int32, device=self.device)
        # 预热/录制时有效长度设为 1（避免 0 长度导致 Softmax 0/0 产生 NaN）
        static_context_lens = torch.ones((batch_size,), dtype=torch.int32, device=self.device)

        # 在独立 CUDA Stream 上预热 3 次，完成 Triton 编译与 cuBLAS workspace 初始化
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                _decode_forward_gpu(
                    self.model,
                    static_input_ids,
                    static_positions,
                    static_slot_mapping,
                    static_block_tables,
                    static_context_lens,
                    self.cache,
                    use_fusion=True,
                )
        torch.cuda.current_stream(self.device).wait_stream(s)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._graph_pool):
            static_logits = _decode_forward_gpu(
                self.model,
                static_input_ids,
                static_positions,
                static_slot_mapping,
                static_block_tables,
                static_context_lens,
                self.cache,
                use_fusion=True,
            )

        self.graphs[batch_size] = graph
        self.static_inputs[batch_size] = (
            static_input_ids,
            static_positions,
            static_slot_mapping,
            static_block_tables,
            static_context_lens,
        )
        self.static_outputs[batch_size] = static_logits

    @torch.inference_mode()
    def run(self, input_ids, request_ids, positions, block_manager):
        """将当前批次数据拷入静态 Buffer 后一键重放 CUDA Graph；未录制档位自动回退到 decode_batch。"""
        batch_size = input_ids.shape[0]
        if batch_size not in self.graphs:
            return decode_batch(
                self.model, input_ids, request_ids, positions, self.cache, block_manager, use_fusion=True
            )

        slot_mapping, block_tables, context_lens = block_manager.prepare_decode_metadata(
            request_ids, positions, device=self.device, max_num_blocks=self.max_num_blocks
        )
        positions_t = torch.tensor(positions, dtype=torch.long, device=self.device)

        s_ids, s_pos, s_slots, s_bt, s_cl = self.static_inputs[batch_size]
        s_ids.copy_(input_ids)
        s_pos.copy_(positions_t)
        s_slots.copy_(slot_mapping)
        s_bt.copy_(block_tables)
        s_cl.copy_(context_lens)

        self.graphs[batch_size].replay()
        return self.static_outputs[batch_size]



@torch.inference_mode()
def prefill_layer(model, hidden_states, layer_id, request_ids, seq_lens, cache, block_manager, *, use_fusion=True):
    layer = model.model.layers[layer_id]

    residual = hidden_states
    hidden_states = layer.input_layernorm(hidden_states)
    hidden_states = prefill_attention_layer(
        model=model,
        hidden_states=hidden_states,
        layer_id=layer_id,
        request_ids=request_ids,
        seq_lens=seq_lens,
        cache=cache,
        block_manager=block_manager,
    )
    return _finish_layer(layer, residual, hidden_states, use_fusion)

@torch.inference_mode()
def prefill_batch(model, input_ids, request_ids, seq_lens, cache, block_manager, *, use_fusion=True):
    hidden_states = model.model.embed_tokens(input_ids)
    for layer_id in range(len(model.model.layers)):
        hidden_states = prefill_layer(
            model=model,
            hidden_states=hidden_states,
            layer_id=layer_id,
            request_ids=request_ids,
            seq_lens=seq_lens,
            cache=cache,
            block_manager=block_manager,
            use_fusion=use_fusion,
        )

    hidden_states = model.model.norm(hidden_states)

    last_indices = []
    cursor = 0
    for seq_len in seq_lens:
        cursor += seq_len
        last_indices.append(cursor - 1)

    last_hidden = hidden_states[0, last_indices]
    logits = model.lm_head(last_hidden).unsqueeze(1)
    return logits
