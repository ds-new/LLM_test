"""练习参考答案（判题器也用它做对照）。

建议：自己做完、或卡住超过 20 分钟以后再看。看完请关掉文件，重新独立写一遍。
全部是纯 numpy 实现，不依赖 torch / gymnasium。
"""
import numpy as np


# ---------------------------------------------------------------- 阶段 1：MDP 与动态规划

def bellman_q(P, R, D, V, gamma):
    # Q(s,a) = Σ_s' P(s'|s,a) [ R(s,a,s') + γ (1 - done) V(s') ]
    return (P * (R + gamma * (1. - D) * V[None, None, :])).sum(-1)


def policy_evaluation(P, R, D, pi, gamma, tol=1e-10, max_iter=100000):
    V = np.zeros(P.shape[0])
    for _ in range(max_iter):
        new = (pi * bellman_q(P, R, D, V, gamma)).sum(1)
        if np.max(np.abs(new - V)) < tol:
            return new
        V = new
    raise RuntimeError("policy evaluation did not converge")


def value_iteration(P, R, D, gamma, tol=1e-10, max_iter=100000):
    V = np.zeros(P.shape[0])
    for _ in range(max_iter):
        new = bellman_q(P, R, D, V, gamma).max(1)
        if np.max(np.abs(new - V)) < tol:
            return new, bellman_q(P, R, D, new, gamma).argmax(1)
        V = new
    raise RuntimeError("value iteration did not converge")


# ---------------------------------------------------------------- 阶段 2：MC 与 TD 预测

def discounted_returns(rewards, gamma):
    out, total = np.zeros(len(rewards)), 0.
    for t in reversed(range(len(rewards))):
        total = rewards[t] + gamma * total
        out[t] = total
    return out


def first_visit_mc_update(Q, N, episode, gamma):
    returns = discounted_returns([r for _, _, r in episode], gamma)
    seen = set()
    for (s, a, _), G in zip(episode, returns):
        if (s, a) in seen:
            continue
        seen.add((s, a))
        N[s, a] += 1
        Q[s, a] += (G - Q[s, a]) / N[s, a]


def td0_update(V, s, r, s_next, terminated, alpha, gamma):
    target = r + gamma * (not terminated) * V[s_next]
    V[s] += alpha * (target - V[s])


# ---------------------------------------------------------------- 阶段 3：表格控制

def epsilon_greedy_probs(q_values, epsilon):
    q_values = np.asarray(q_values, dtype=float)
    best = q_values == q_values.max()
    return epsilon / len(q_values) + (1 - epsilon) * best / best.sum()


def sarsa_target(r, q_next_sa, terminated, gamma):
    return r + gamma * (not terminated) * q_next_sa


def q_learning_target(r, q_next_row, terminated, gamma):
    return r + gamma * (not terminated) * np.max(q_next_row)


def expected_sarsa_target(r, q_next_row, epsilon, terminated, gamma):
    expectation = float(np.dot(epsilon_greedy_probs(q_next_row, epsilon), q_next_row))
    return r + gamma * (not terminated) * expectation


def double_q_target(r, q_select_next_row, q_eval_next_row, terminated, gamma):
    best = int(np.argmax(q_select_next_row))
    return r + gamma * (not terminated) * q_eval_next_row[best]


# ---------------------------------------------------------------- 阶段 4：DQN

def dqn_targets(rewards, terminated, next_q_target, gamma):
    return rewards + gamma * (1. - terminated) * next_q_target.max(1)


def double_dqn_targets(rewards, terminated, next_q_online, next_q_target, gamma):
    best = next_q_online.argmax(1)
    return rewards + gamma * (1. - terminated) * next_q_target[np.arange(len(best)), best]


def huber_loss(pred, target, delta=1.):
    x = np.abs(pred - target)
    return float(np.mean(np.where(x < delta, .5 * x ** 2, delta * (x - .5 * delta))))


# ---------------------------------------------------------------- 阶段 5：策略梯度

def softmax(logits):
    z = logits - logits.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def softmax_logprob_grad(logits, action):
    grad = -softmax(np.asarray(logits, dtype=float))
    grad[action] += 1.
    return grad


def reinforce_grad(logits, actions, returns, baseline=0.):
    grad = -softmax(np.asarray(logits, dtype=float))
    grad[np.arange(len(actions)), actions] += 1.
    return grad * (np.asarray(returns) - baseline)[:, None]


# ---------------------------------------------------------------- 阶段 6：Actor-Critic、PPO 与 TRPO

def gae(rewards, values, next_values, terminated, truncated, gamma, lam):
    adv, last = np.zeros(len(rewards)), 0.
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * (not terminated[t]) * next_values[t] - values[t]
        last = delta + gamma * lam * (not (terminated[t] or truncated[t])) * last
        adv[t] = last
    return adv, adv + np.asarray(values)


def ppo_clip_objective(logp_new, logp_old, adv, eps):
    ratio = np.exp(logp_new - logp_old)
    return float(np.mean(np.minimum(ratio * adv, np.clip(ratio, 1 - eps, 1 + eps) * adv)))


def ppo_clip_grad(logp_new, logp_old, adv, eps):
    ratio = np.exp(logp_new - logp_old)
    clipped = ((adv > 0) & (ratio > 1 + eps)) | ((adv < 0) & (ratio < 1 - eps))
    return np.where(clipped, 0., ratio * adv) / len(adv)


def conjugate_gradient(Avp, b, iters=10, tol=1e-10):
    x = np.zeros(len(b))
    r = np.array(b, dtype=float)
    p = r.copy()
    rr = r @ r
    for _ in range(iters):
        if rr < tol:
            break
        Ap = Avp(p)
        alpha = rr / (p @ Ap)
        x = x + alpha * p
        r = r - alpha * Ap
        rr_new = r @ r
        p = r + rr_new / rr * p
        rr = rr_new
    return x


def softmax_fvp(probs, v):
    probs, v = np.asarray(probs, dtype=float), np.asarray(v, dtype=float)
    return probs * v - probs * (probs * v).sum(-1, keepdims=True)


def trpo_full_step(g, Fvp, max_kl, cg_iters=10):
    x = conjugate_gradient(Fvp, g, cg_iters)
    return np.sqrt(2 * max_kl / (x @ Fvp(x))) * x


def backtracking_line_search(theta, full_step, surrogate, kl, max_kl, coef=.8, max_steps=10):
    base = surrogate(theta)
    for k in range(max_steps):
        trial = theta + coef ** k * full_step
        if kl(trial) <= max_kl and surrogate(trial) > base:
            return trial, coef ** k
    return theta, 0.


# ---------------------------------------------------------------- 阶段 7：LLM 场景的 RL

def grpo_advantages(rewards, eps=1e-6):
    rewards = np.asarray(rewards, dtype=float)
    if len(rewards) < 2:
        raise ValueError("GRPO needs at least 2 samples per group")
    return (rewards - rewards.mean()) / (rewards.std(ddof=1) + eps)


def rloo_advantages(rewards):
    rewards = np.asarray(rewards, dtype=float)
    if len(rewards) < 2:
        raise ValueError("RLOO needs at least 2 samples per group")
    return rewards - (rewards.sum() - rewards) / (len(rewards) - 1)


def kl_estimators(logp, logp_ref):
    log_ratio = np.asarray(logp_ref) - np.asarray(logp)   # log(π_ref/π)，样本来自 π
    k1 = -log_ratio
    k2 = .5 * log_ratio ** 2
    k3 = np.exp(log_ratio) - log_ratio - 1.
    return k1, k2, k3


def aggregate_loss(token_loss, mask, mode):
    token_loss, mask = np.asarray(token_loss, dtype=float), np.asarray(mask, dtype=float)
    if mode == "token-mean":
        return float((token_loss * mask).sum() / mask.sum())
    per_seq_sum = (token_loss * mask).sum(1)
    if mode == "seq-mean-token-mean":
        return float(np.mean(per_seq_sum / mask.sum(1)))
    if mode == "seq-mean-token-sum":
        return float(np.mean(per_seq_sum))
    raise ValueError(f"unknown mode {mode}")
