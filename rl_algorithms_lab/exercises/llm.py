"""阶段 7 练习：LLM 后训练里的 RL 组件（与 verl 等框架中的实现一一对应）。

    python -m rl_algorithms_lab.exercises.check --stage 7

做完后去 llm_rl/ 看这些组件如何拼成完整的 GRPO / RLOO / PPO 训练循环。
"""
import numpy as np


def grpo_advantages(rewards, eps=1e-6):
    """E7.1 GRPO 组内归一化优势（同一个 prompt 采样 G 个回答，rewards 形状 [G]）。

        A_i = (r_i - mean(r)) / (std(r) + eps)

    std 用无偏估计（ddof=1，与 torch.std 默认一致）。G<2 时抛 ValueError。
    思考：一组全对或全错时 A 全为 0——这组数据对梯度没有贡献。这对"难度筛选"意味着什么？
    """
    raise NotImplementedError


def rloo_advantages(rewards):
    """E7.2 RLOO（REINFORCE Leave-One-Out）：用其余 G-1 个样本的均值做 baseline。

        A_i = r_i - (Σ_j r_j - r_i) / (G - 1)

    G<2 时抛 ValueError。思考：为什么 leave-one-out 的 baseline 能保证无偏，而直接减组均值有（小的）偏差？
    """
    raise NotImplementedError


def kl_estimators(logp, logp_ref):
    """E7.3 KL(π‖π_ref) 的三种单样本估计（样本 a ~ π），逐 token 返回 (k1, k2, k3)。

        记 x = logp_ref - logp = log(π_ref/π)
        k1 = -x                 无偏，但可能为负、方差大
        k2 = x² / 2             有偏，非负、方差小
        k3 = exp(x) - x - 1     无偏且非负（verl 中 kl_loss_type="low_var_kl"）

    参考 John Schulman 的博文 "Approximating KL Divergence"。
    """
    raise NotImplementedError


def aggregate_loss(token_loss, mask, mode):
    """E7.4 把 [B, T] 的逐 token 损失聚合成标量，mask 为 1 表示有效 token。

        "token-mean"           Σ(loss·mask) / Σmask          所有 token 等权
        "seq-mean-token-mean"  mean_b( Σ_t(loss·mask) / Σ_t mask )  每条序列等权（原始 GRPO）
        "seq-mean-token-sum"   mean_b( Σ_t(loss·mask) )

    思考：长回答和短回答在三种方式下各自获得多大权重？这与 DAPO / Dr.GRPO 讨论的长度偏差有什么关系？
    """
    raise NotImplementedError
