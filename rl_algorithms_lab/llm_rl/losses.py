"""Actor 损失与它对 logits 的解析梯度（verl 等框架里 autograd 替你算的那部分）。

逐 token 损失（最小化）：
    ℓ_t = -min(ρ_t A_t, clip(ρ_t, 1-ε, 1+ε) A_t)  +  β · KL_t  -  c_ent · H_t
    ρ_t = π(a_t|s_t) / π_old(a_t|s_t)
总损失 = Σ_{b,t} w_{b,t} ℓ_{b,t}，权重 w 由聚合方式决定（见 exercises E7.4）。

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


def actor_loss_and_grad(logits, tokens, mask, old_logp, ref_logp, adv, clip_ratio=.2,
                        kl_coef=0., kl_type="k3", entropy_coef=0., agg_mode="token-mean"):
    """logits: [B, L, V]；其余 [B, L]。返回 (loss, ∂loss/∂logits, 统计量)。"""
    lsm = log_softmax(logits)
    probs = np.exp(lsm)
    logp = np.take_along_axis(lsm, tokens[..., None], -1)[..., 0]
    ratio = np.exp(logp - old_logp)
    surrogate = np.minimum(ratio * adv, np.clip(ratio, 1 - clip_ratio, 1 + clip_ratio) * adv)
    clipped = ((adv > 0) & (ratio > 1 + clip_ratio)) | ((adv < 0) & (ratio < 1 - clip_ratio))
    kl, dkl_dlogp = kl_value_and_grad(logp, ref_logp, kl_type)
    entropy = -(probs * lsm).sum(-1)
    token_loss = -surrogate + kl_coef * kl - entropy_coef * entropy
    w = aggregation_weights(mask, agg_mode)
    loss = float((w * token_loss).sum())

    dloss_dlogp = np.where(clipped, 0., -ratio * adv) + kl_coef * dkl_dlogp
    onehot = np.zeros_like(probs)
    np.put_along_axis(onehot, tokens[..., None], 1., -1)
    dlogp_dz = onehot - probs
    dentropy_dz = -probs * (lsm + entropy[..., None])
    grad = w[..., None] * (dloss_dlogp[..., None] * dlogp_dz - entropy_coef * dentropy_dz)

    valid = mask.astype(bool)
    # 总损失按同一组聚合权重拆成三项：pg_loss + kl_term + entropy_term == loss
    stats = {"clip_frac": float(clipped[valid].mean()), "entropy": float(entropy[valid].mean()),
             "kl_loss": float(kl[valid].mean()), "ratio_max": float(ratio[valid].max()),
             "pg_loss": float((w * -surrogate).sum()), "kl_term": float((w * kl_coef * kl).sum()),
             "entropy_term": float((w * -entropy_coef * entropy).sum())}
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
