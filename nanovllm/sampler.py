import torch
from torch import nn

class Sampler(nn.Module):
    @torch.inference_mode()
    def forward(self, logits, temperatures):
        """
        logits:       [B, vocab_size]
        temperatures: [B]，每条请求的温度
        返回:          [B, 1]，每条请求的下一个 token ID
        """
        logits = logits.float()
        greedy_ids = logits.argmax(dim=-1, keepdim = True)

        greedy_mask = temperatures == 0 # temperature=0 的行最终选择 greedy 结果
        safe_temperatures = torch.where(
            greedy_mask, # condition
            torch.ones_like(temperatures),
            temperatures,
        )

        logits = logits - logits.amax(dim=-1, keepdim=True)
        scaled_logits = logits / safe_temperatures.unsqueeze(1)
        probs = torch.softmax(scaled_logits, dim=-1)

        noise = torch.empty_like(probs).exponential_(1) # 创建一个和probs形状相同的张量，并填上服从常数为1的指数分布的数字
        noise = noise.clamp_min_(1e-10)
        sampled_ids = (probs / noise).argmax(dim=-1, keepdim=True)

        return torch.where(
            greedy_mask.unsqueeze(1),
            greedy_ids,
            sampled_ids,
        )