"""实验 4：策略梯度为什么需要 baseline——从方差到 RLOO / GRPO。

    python -m rl_algorithms_lab.experiments.pg_baseline_variance

环境：5 臂老虎机，奖励 = offset + μ_a + 噪声，策略是 softmax(θ)。
真实梯度 ∇J = Σ_a π_a μ_a (e_a - π) 与 offset 无关；但单样本估计 (r - b)·∇log π(a)
的**方差**随 offset 平方增长——除非减去合适的 baseline b。

第一部分：固定 θ，统计各估计器与真实梯度的均方误差（方差）。
第二部分：同样的学习率与 batch，比较学习速度：
  - no baseline        原始 REINFORCE
  - RLOO               b = 同 batch 其余样本的平均（无偏）
  - GRPO-style         (r - mean) / std（有偏但尺度不变，LLM RL 中常用）

你应该看到：offset 越大，无 baseline 的方差越大、学习越慢甚至发散；RLOO / GRPO 基本不受影响。
思考：LLM 的奖励常是 0/1 正确率——如果模型已经 90% 正确，不减 baseline 会怎样？
"""
import argparse

import numpy as np

from ._common import plt, save

MU = np.array([0., .2, .4, .6, 1.])


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def grad_samples(theta, offset, batch, baseline, rng):
    """返回 batch 平均后的梯度估计，以及抽到的奖励。"""
    pi = softmax(theta)
    actions = rng.choice(len(pi), size=batch, p=pi)
    rewards = offset + MU[actions] + rng.normal(size=batch)
    if baseline == "none":
        weights = rewards
    elif baseline == "RLOO":
        weights = rewards - (rewards.sum() - rewards) / (batch - 1)
    elif baseline == "GRPO-style":
        weights = (rewards - rewards.mean()) / (rewards.std(ddof=1) + 1e-6)
    elif baseline == "oracle V":
        weights = rewards - (offset + pi @ MU)
    score = -np.tile(pi, (batch, 1))
    score[np.arange(batch), actions] += 1.          # ∇_θ log π(a) = e_a - π
    return (weights[:, None] * score).mean(0)


def variance_table(rng, batch=8, trials=20000):
    theta = np.array([.5, 0., 0., 0., -.5])
    pi = softmax(theta)
    true_grad = pi * MU - pi * (pi @ MU)
    print(f"固定 θ，batch={batch}：估计梯度与真实梯度的均方误差（越小越好）")
    print(f"  {'offset':>6s} " + " ".join(f"{b:>12s}" for b in ("none", "RLOO", "oracle V")))
    for offset in (0., 5., 20.):
        row = []
        for baseline in ("none", "RLOO", "oracle V"):
            errors = [np.sum((grad_samples(theta, offset, batch, baseline, rng) - true_grad) ** 2)
                      for _ in range(trials)]
            row.append(np.mean(errors))
        print(f"  {offset:>6.0f} " + " ".join(f"{v:>12.4f}" for v in row))


def learning_curves(offset, iterations, runs, batch, lr, rng):
    curves = {}
    for baseline in ("none", "RLOO", "GRPO-style"):
        prob_best = np.zeros((runs, iterations))
        for run in range(runs):
            theta = np.zeros(len(MU))
            for t in range(iterations):
                theta += lr * grad_samples(theta, offset, batch, baseline, rng)
                prob_best[run, t] = softmax(theta)[-1]
        curves[baseline] = prob_best.mean(0)
    return curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offset", type=float, default=10.)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=.1)
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    variance_table(rng, args.batch)
    pyplot = plt()
    fig, axes = pyplot.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    print(f"\n学习 {args.iterations} 次后选到最优臂的概率：")
    for ax, offset in zip(axes, (0., args.offset)):
        for name, curve in learning_curves(offset, args.iterations, args.runs, args.batch, args.lr, rng).items():
            ax.plot(curve, label=name)
            print(f"  offset={offset:<5} {name:12s} {curve[-1]:.3f}")
        ax.set(xlabel="update", ylabel="π(best arm)", title=f"reward offset = {offset}", ylim=(0, 1))
        ax.legend()
    save(fig, "pg_baseline_variance")


if __name__ == "__main__":
    main()
