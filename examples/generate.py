"""无 KV Cache 的朴素自回归解码基线（每步重算完整序列，用于与缓存引擎对照）。"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

if __name__ == "__main__":
    model_id = "Qwen/Qwen3-0.6B"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id).to(device).eval()

    prompt = tokenizer("The capital of France is", return_tensors="pt").to(device)
    ids = prompt.input_ids  # [1, seq_len]

    eos = model.generation_config.eos_token_id
    stop_ids = {eos} if isinstance(eos, int) else set(eos)

    with torch.inference_mode():
        for _ in range(16):
            # use_cache=False：每生成一个新词都重新计算整条历史序列，复杂度 O(T^2)
            logits = model(input_ids=ids, use_cache=False).logits  # [1, cur_len, vocab_size]
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # [1, 1]
            print(f"当前序列长度: {ids.shape[1]}, 预测下一个 token ID: {next_token.item()}")

            ids = torch.cat([ids, next_token], dim=1)
            if next_token.item() in stop_ids:
                break

        reference = model.generate(
            **prompt, max_new_tokens=16, do_sample=False, eos_token_id=eos
        )

    assert torch.equal(ids, reference)
    print(tokenizer.decode(ids[0], skip_special_tokens=True))
