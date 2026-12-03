"""Actor 损失与它对 logits 的解析梯度（verl 等框架里 autograd 替你算的那部分）。

逐 token 损失（最小化）：
    ℓ_t = -min(ρ_t A_t, clip(ρ_t, 1-ε, 1+ε) A_t)  +  β · KL_t  -  c_ent · H_t
    ρ_t = π(a_t|s_t) / π_old(a_t|s_t)
总损失 = Σ_{b,t} w_{b,t} ℓ_{b,t}，权重 w 由聚合方式决定（见 exercises E7.4）。

代理目标（surrogate）可以换成另外三种，逐 token 损失里的第一项随之改变：
    clip      -min(ρ_t A_t, clip(ρ_t, 1-ε_low, 1+ε_high) A_t)        PPO / GRPO；ε_high > ε_low 即 DAPO 的 Clip-Higher
    seq-clip  -min(s_i A_i, clip(s_i, 1-ε_low, 1+ε_high) A_i)          GSPO：s_i = (π(y_i)/π_old(y_i))^(1/|y_i|)，整条回答一个比值
    gauss     -ω_t ρ_t A_t，ω_t = exp(-(log ρ_t)² / 2σ²)（ω 不参与求导）  GIPO：用高斯权重软性地压低远离 1 的比值，不做硬裁剪
    none      -ρ_t A_t                                                  不加任何限制的重要性采样

链式法则只需三个局部导数：
    ∂ log π(a)/∂z = e_a - π                 （E5.1）
    ∂(-min(...))/∂ log π = -ρA 或 0（被裁剪） （E6.3）
    ∂H/∂z_j = -π_j (log π_j + H)
"""
import numpy as np

from .policy import log_softmax, softmax


def aggregation_weights(mask, mode):
    """返回 w[B,L]，使 Σ w·ℓ 等于对应的聚合方式。"""
    mask = mask.astype(float)
    if mode == "token-mean":
        return mask / mask.sum()
    lengths = np.maximum(mask.sum(1, keepdims=True), 1.)
    if mode == "seq-mean-token-mean":
        return mask / lengths / len(mask)
    if mode == "seq-mean-token-sum":
        return mask / len(mask)
    raise ValueError(f"unknown loss_agg_mode {mode}")


def kl_value_and_grad(logp, ref_logp, kind):
    """单样本 KL 估计及其对 logp 的导数。kind ∈ {k1, k2, k3}。"""
    x = ref_logp - logp
    if kind == "k1":
        return -x, np.ones_like(x)
    if kind == "k2":
        return .5 * x ** 2, -x
    if kind == "k3":
        return np.exp(x) - x - 1., 1. - np.exp(x)
    raise ValueError(kind)


SURROGATES = ("clip", "seq-clip", "gauss", "none")


def policy_term(logp, old_logp, adv, mask, surrogate="clip", clip_low=.2, clip_high=.2, sigma=1.,
                ratio_bounds=(1e-3, 1e3)):
    """策略项。返回 (逐 token 的代理目标 [B,L], 它的负值对 logp 的导数 [B,L], 序列级部分, 统计量)。

    逐 token 的两项还要乘聚合权重 w；"序列级部分"是 GSPO 用的 (pg_loss, ∂pg_loss/∂logp)，其余代理目标为 None。
    m_t 是每个 token 的梯度 -m_t·A_t·∇log π 里的乘子：没有任何限制时 m_t = ρ_t，被裁剪的 token m_t = 0，
    GIPO 的 m_t = ω_t ρ_t。被裁剪的比例和 m_t 的平均值衡量这批数据被用上了多少。
    """
    valid = mask.astype(bool)
    ratio = np.exp(logp - old_logp)
    sequence_part = None
    if surrogate == "clip":
        value = np.minimum(ratio * adv, np.clip(ratio, 1 - clip_low, 1 + clip_high) * adv)
        clipped = ((adv > 0) & (ratio > 1 + clip_high)) | ((adv < 0) & (ratio < 1 - clip_low))
        multiplier = np.where(clipped, 0., ratio)
    elif surrogate == "gauss":
        trust = np.exp(-.5 * (np.log(np.clip(ratio, *ratio_bounds)) / sigma) ** 2)       # 当作常数，不求导
        multiplier, clipped = trust * ratio, np.zeros_like(valid)
        value = multiplier * adv
    elif surrogate == "none":
        multiplier, clipped, value = ratio, np.zeros_like(valid), ratio * adv
    elif surrogate == "seq-clip":
        lengths = np.maximum(mask.sum(1), 1.)
        seq_ratio = np.exp(((logp - old_logp) * mask).sum(1) / lengths)                  # 逐 token 比值的几何平均
        seq_adv = (adv * mask).sum(1) / lengths                                           # 组内优势对一条回答的各 token 相同
        seq_value = np.minimum(seq_ratio * seq_adv, np.clip(seq_ratio, 1 - clip_low, 1 + clip_high) * seq_adv)
        clipped_seq = ((seq_adv > 0) & (seq_ratio > 1 + clip_high)) | ((seq_adv < 0) & (seq_ratio < 1 - clip_low))
        clipped = np.broadcast_to(clipped_seq[:, None], mask.shape)
        multiplier = np.where(clipped, 0., seq_ratio[:, None])
        # ∂s_i/∂log π(y_{i,t}) = s_i / |y_i|；GSPO 的目标对回答取平均（每条回答一项）
        sequence_part = (float(-seq_value.mean()),
                         -(multiplier * seq_adv[:, None] / lengths[:, None]) * mask / len(mask))
        value = np.zeros_like(ratio)
    else:
        raise ValueError(f"unknown surrogate {surrogate}")
    dtoken = np.zeros_like(ratio) if sequence_part else -multiplier * adv
    n_clipped, lengths = (clipped & valid).sum(1), valid.sum(1)
    stats = {"clip_frac": float(clipped[valid].mean()), "ratio_max": float(ratio[valid].max()),
             "pg_weight": float(multiplier[valid].mean()),
             # 有多少条回答"只有一部分 token 被裁剪"：逐 token 裁剪才会出现，序列级裁剪恒为 0
             "partial_clip_frac": float(np.mean((n_clipped > 0) & (n_clipped < lengths)))}
    return value, dtoken, sequence_part, stats


def actor_loss_and_grad(logits, tokens, mask, old_logp, ref_logp, adv, clip_ratio=.2,
                        kl_coef=0., kl_type="k3", entropy_coef=0., agg_mode="token-mean",
                        clip_ratio_high=None, surrogate="clip", sigma=1.):
    """logits: [B, L, V]；其余 [B, L]。返回 (loss, ∂loss/∂logits, 统计量)。"""
    lsm = log_softmax(logits)
    probs = np.exp(lsm)
    logp = np.take_along_axis(lsm, tokens[..., None], -1)[..., 0]
    value, dpg_dlogp, sequence_part, stats = policy_term(
        logp, old_logp, adv, mask, surrogate, clip_ratio, clip_ratio if clip_ratio_high is None else clip_ratio_high,
        sigma)
    kl, dkl_dlogp = kl_value_and_grad(logp, ref_logp, kl_type)
    entropy = -(probs * lsm).sum(-1)
    token_loss = -value + kl_coef * kl - entropy_coef * entropy
    w = aggregation_weights(mask, agg_mode)
    loss = float((w * token_loss).sum())

    dloss_dlogp = dpg_dlogp + kl_coef * dkl_dlogp
    onehot = np.zeros_like(probs)
    np.put_along_axis(onehot, tokens[..., None], 1., -1)
    dlogp_dz = onehot - probs
    dentropy_dz = -probs * (lsm + entropy[..., None])
    grad = w[..., None] * (dloss_dlogp[..., None] * dlogp_dz - entropy_coef * dentropy_dz)
    pg_loss = float((w * -value).sum())
    if sequence_part:
        pg_loss, dseq_dlogp = sequence_part
        loss += pg_loss
        grad = grad + dseq_dlogp[..., None] * dlogp_dz

    valid = mask.astype(bool)
    # 总损失按同一组聚合权重拆成三项：pg_loss + kl_term + entropy_term == loss
    stats.update({"entropy": float(entropy[valid].mean()), "kl_loss": float(kl[valid].mean()), "pg_loss": pg_loss,
                  "kl_term": float((w * kl_coef * kl).sum()),
                  "entropy_term": float((w * -entropy_coef * entropy).sum())})
    return loss, grad, stats


def exact_kl(logits, ref_logits, mask):
    """被访问状态上的精确 KL(π‖π_ref)，按有效 token 平均——只有表格策略才能这么奢侈地监控。"""
    lp, lq = log_softmax(logits), log_softmax(ref_logits)
    kl = (np.exp(lp) * (lp - lq)).sum(-1)
    return float(kl[mask.astype(bool)].mean())


def entropy_of(logits, mask):
    lp = log_softmax(logits)
    return float((-(np.exp(lp) * lp).sum(-1))[mask.astype(bool)].mean())


__all__ = ["aggregation_weights", "kl_value_and_grad", "actor_loss_and_grad", "exact_kl",
           "entropy_of", "softmax"]
