"""表格版"语言模型"：logits 查表 + 手写梯度 + Adam。

真实 LLM 用 Transformer 把整个前缀映射成下一个 token 的 logits；这里用 (prompt, 位置, 已生成数字之和)
直接查一张 logits 表——它恰好是该任务的充分统计量，所以能用极小的计算复现 RL 训练的全部动态，
同时每一个梯度都看得见。区别只在于：表格之间不共享参数，不会"泛化"到没见过的状态。
"""
from dataclasses import dataclass

import numpy as np


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def log_softmax(z):
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


@dataclass
class Rollout:
    prompt_ids: np.ndarray   # [B]
    tokens: np.ndarray       # [B, L]
    mask: np.ndarray         # [B, L] 1 = 有效 token（含 EOS）
    partial: np.ndarray      # [B, L] 生成该 token 之前的数字和（状态的一部分）
    logp: np.ndarray         # [B, L] 采样时策略给出的 log 概率（即 old_log_prob）

    @property
    def lengths(self):
        return self.mask.sum(1)


class TabularPolicy:
    def __init__(self, task, seed=0, prior_noise=.3, digit_bias=-.3, eos_start=-2.5, eos_slope=.7):
        self.task = task
        rng = np.random.default_rng(seed)
        shape = (len(task.targets), task.max_len, task.max_sum + 1, task.vocab)
        # "预训练先验"：偏爱小数字，越往后越想结束；再加一点随机性。初始正确率不高但不为 0。
        prior = np.zeros(shape)
        prior[..., :task.n_digits] = digit_bias * np.arange(task.n_digits)
        prior[..., task.eos] = eos_start + eos_slope * np.arange(task.max_len)[None, :, None]
        self.logits = prior + rng.normal(scale=prior_noise, size=shape)

    def copy(self):
        clone = object.__new__(TabularPolicy)
        clone.task, clone.logits = self.task, self.logits.copy()
        return clone

    def state_logits(self, prompt_ids, positions, partial):
        return self.logits[prompt_ids, positions, partial]

    def sample(self, prompt_ids, rng, greedy=False, temperature=1.):
        task = self.task
        B, L = len(prompt_ids), task.max_len
        tokens = np.full((B, L), task.eos)
        mask = np.zeros((B, L))
        partial = np.zeros((B, L), dtype=int)
        logp = np.zeros((B, L))
        running = np.zeros(B, dtype=int)
        alive = np.ones(B, dtype=bool)
        for pos in range(L):
            z = self.state_logits(prompt_ids, np.full(B, pos), running)
            if greedy:
                actions = z.argmax(1)
            else:
                probs = softmax(z / temperature)
                actions = (probs.cumsum(1) > rng.random((B, 1))).argmax(1)
            lp = log_softmax(z)[np.arange(B), actions]
            tokens[alive, pos] = actions[alive]
            mask[alive, pos] = 1.
            partial[alive, pos] = running[alive]
            logp[alive, pos] = lp[alive]
            is_digit = actions != task.eos
            running = np.where(alive & is_digit, running + actions, running)
            alive &= is_digit
            if not alive.any():
                break
        return Rollout(prompt_ids, tokens, mask, partial, logp)

    def token_logits(self, rollout):
        """[B, L, vocab]，每个位置生成该 token 时的 logits。"""
        B, L = rollout.tokens.shape
        positions = np.broadcast_to(np.arange(L), (B, L))
        return self.logits[rollout.prompt_ids[:, None], positions, rollout.partial]

    def log_probs(self, rollout):
        lsm = log_softmax(self.token_logits(rollout))
        return np.take_along_axis(lsm, rollout.tokens[..., None], -1)[..., 0]

    def scatter_grad(self, rollout, grad_logits):
        """把 [B, L, vocab] 的 ∂loss/∂logits 加回到 logits 表上同形的梯度里。"""
        grad = np.zeros_like(self.logits)
        B, L = rollout.tokens.shape
        positions = np.broadcast_to(np.arange(L), (B, L))
        np.add.at(grad, (np.broadcast_to(rollout.prompt_ids[:, None], (B, L)), positions, rollout.partial),
                  grad_logits * rollout.mask[..., None])
        return grad


def success_probability(policy):
    """按当前策略采样（temperature = 1）时每个 prompt 答对的概率，精确计算，没有采样噪声。

    表格策略的状态只有（位置, 已有数字和），所以可以把"走到每个状态的概率"逐位置往前推。
    """
    task = policy.task
    prompts, n_sums = np.arange(len(task.targets)), task.max_sum + 1
    reach = np.zeros((len(prompts), n_sums))
    reach[:, 0] = 1.
    success = np.zeros(len(prompts))
    for pos in range(task.max_len):
        probs = softmax(policy.logits[:, pos])                       # [prompt, 数字和, token]
        success += reach[prompts, task.targets] * probs[prompts, task.targets, task.eos]
        moved = np.zeros_like(reach)
        for digit in range(task.n_digits):
            moved[:, digit:] += (reach * probs[:, :, digit])[:, :n_sums - digit]
        reach = moved
    return success


class Adam:
    def __init__(self, shape, lr, betas=(.9, .999), eps=1e-8):
        self.lr, self.betas, self.eps = lr, betas, eps
        self.m, self.v, self.t = np.zeros(shape), np.zeros(shape), 0

    def step(self, params, grad):
        self.t += 1
        b1, b2 = self.betas
        self.m = b1 * self.m + (1 - b1) * grad
        self.v = b2 * self.v + (1 - b2) * grad ** 2
        m_hat, v_hat = self.m / (1 - b1 ** self.t), self.v / (1 - b2 ** self.t)
        params -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
