"""分页 KV 缓存读写一致性与单步解码数值对齐测试。"""

import torch
from nanovllm.engine import load_model
from nanovllm.block_manager import BlockManager, PagedKVCache

model, tokenizer = load_model()

with torch.inference_mode():
    inputs = tokenizer("The capital of France is", return_tensors="pt").to(model.device)
    out = model(**inputs, use_cache=True)
    source = out.past_key_values

    # HuggingFace DynamicCache 单层形状: [batch_size, num_kv_heads, num_tokens, head_dim]
    first_key = source.key_cache[0]
    _, num_kv_heads, num_tokens, head_dim = first_key.shape
    num_layers = len(source.key_cache)

    block_size = 4
    num_blocks = (num_tokens + block_size - 1) // block_size

    bm = BlockManager(num_blocks, block_size)
    cache = PagedKVCache(
        num_layers=num_layers,
        num_blocks=num_blocks,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        device=first_key.device,
        dtype=first_key.dtype,
    )

    # 1. 验证全部层的向量化分页写入与读回完全一致
    cache.write_from_cache(7, source, bm)
    print("请求 7 的物理块表：", bm.block_tables[7])

    for layer_id in range(num_layers):
        keys, values = cache.read(layer_id, 7, num_tokens, bm)
        expected_keys = source.key_cache[layer_id][0].transpose(0, 1)
        expected_values = source.value_cache[layer_id][0].transpose(0, 1)
        assert torch.equal(keys, expected_keys), f"第 {layer_id} 层 K 不一致"
        assert torch.equal(values, expected_values), f"第 {layer_id} 层 V 不一致"

    print(f"通过：全部 {num_layers} 层的 K/V 向量化写入、读回后完全一致")

    # 2. 验证从分页缓存恢复后参与下一步解码的预测结果与原缓存一致
    restored = cache.to_dynamic_cache(7, num_tokens, bm)
    next_id = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    original_out = model(input_ids=next_id, past_key_values=source, use_cache=True)
    restored_out = model(input_ids=next_id, past_key_values=restored, use_cache=True)

    original_token = original_out.logits[:, -1, :].argmax(dim=-1).item()
    restored_token = restored_out.logits[:, -1, :].argmax(dim=-1).item()

    print("原缓存预测：", original_token)
    print("分页缓存恢复后预测：", restored_token)
    assert original_token == restored_token, "两边预测的 token 不一致"
    print("通过：恢复后的缓存能正确完成下一轮 decode")
