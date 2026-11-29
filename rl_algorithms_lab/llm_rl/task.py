"""玩具"可验证奖励"任务：用最少的零件复刻 LLM RLVR 的结构。

prompt   = 一个目标整数 t（相当于一道数学题）
response = 自回归生成的 token 序列：数字 token 0..D-1，或结束符 EOS；最长 L 个 token
reward   = 1 当且仅当在 L 步内输出了 EOS，且数字之和恰好等于 t；否则 0（规则判定，不用奖励模型）

和真实 LLM 的对应关系：
- 同一个 prompt 采样多条回答 → GRPO / RLOO 的"组"；
- 回答长度可变、有 EOS、会被截断 → 需要 mask、需要决定损失如何在 token 间聚合；
- 奖励只在序列末尾给出 → 稀疏的结果奖励（outcome reward），信用分配靠优势估计。
"""
import numpy as np


class DigitSumTask:
    def __init__(self, n_digits=4, max_len=6, targets=tuple(range(1, 13))):
        self.n_digits = n_digits
        self.eos = n_digits                 # 最后一个 token 是 EOS
        self.vocab = n_digits + 1
        self.max_len = max_len
        self.targets = np.asarray(targets)
        self.max_sum = (n_digits - 1) * max_len
        if self.targets.max() > self.max_sum:
            raise ValueError("some targets are unreachable")

    def reward(self, prompt_ids, tokens, mask):
        """tokens/mask: [B, L]。返回 [B] 的 0/1 奖励。"""
        valid = mask.astype(bool)
        is_eos = (tokens == self.eos) & valid
        finished = is_eos.any(1)
        digit_sum = np.where(valid & ~is_eos, tokens, 0).sum(1)
        return (finished & (digit_sum == self.targets[prompt_ids])).astype(float)

    def decode(self, tokens, mask):
        """把一条回答转成可读字符串，例如 '3 1 2 <eos>'。"""
        out = []
        for token, keep in zip(tokens, mask):
            if not keep:
                break
            out.append("<eos>" if token == self.eos else str(int(token)))
        return " ".join(out)
