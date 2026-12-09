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
def decode_layer(model, hidden_states, layer_id, request_ids, positions, cache, block_manager, *, use_fusion=True):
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
    )
    return _finish_layer(layer, residual, hidden_states, use_fusion)


@torch.inference_mode()
def decode_batch(model, input_ids, request_ids, positions, cache, block_manager, *, use_fusion=True):
    """多请求批量解码一步：共享一次模型权重访存，同时推进 B 条不同长度的序列。
    - input_ids: [B, 1]（每条请求本轮待编码的最新 1 个 token）
    - 返回 logits: [B, 1, vocab_size]
    """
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
