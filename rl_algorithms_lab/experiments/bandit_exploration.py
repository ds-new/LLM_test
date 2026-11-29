"""实验 0：多臂老虎机上的探索与利用（Sutton & Barto 第 2 章 10-armed testbed）。

    python -m rl_algorithms_lab.experiments.bandit_exploration

对比 纯贪心 / ε-greedy / 乐观初值 / UCB。没有状态转移，只剩"探索 vs 利用"这一个问题。
你应该看到：
- 纯贪心很快锁死在次优臂上，最优动作比例停在 ~1/3；
- ε=0.1 早期学得快，但永远有 10% 随机动作，平均奖励封顶；ε=0.01 起步慢，
  步数够多时平均奖励反超（试 --runs 500 --steps 6000）；
- 乐观初值（Q0=5）靠"失望"驱动早期探索；UCB 按不确定性探索，通常最好。
思考：这些技巧在 DQN（ε 衰减）、PPO（熵正则）、LLM RL（温度采样、组内多样性）里分别对应什么？
"""
import argparse

import numpy as np

from ._common import plt, save


def run(n_runs=2000, steps=1000, arms=10, seed=0):
    rng = np.random.default_rng(seed)
    true_q = rng.normal(size=(n_runs, arms))
    best = true_q.argmax(1)
    agents = {"greedy (eps=0)": dict(eps=0.), "eps=0.01": dict(eps=.01), "eps=0.1": dict(eps=.1),
              "optimistic Q0=5, greedy": dict(eps=0., q0=5., alpha=.1), "UCB c=2": dict(ucb=2.)}
    results = {}
    rows = np.arange(n_runs)
    for name, spec in agents.items():
        q = np.full((n_runs, arms), spec.get("q0", 0.))
        n = np.zeros((n_runs, arms))
        rewards, optimal = np.zeros(steps), np.zeros(steps)
        for t in range(steps):
            if "ucb" in spec:
                bonus = spec["ucb"] * np.sqrt(np.log(t + 1) / np.maximum(n, 1e-12))
                actions = np.where(n == 0, np.inf, q + bonus).argmax(1)
            else:
                # 并列时随机打破：加一个极小噪声
                greedy = (q + rng.random(q.shape) * 1e-9).argmax(1)
                explore = rng.random(n_runs) < spec["eps"]
                actions = np.where(explore, rng.integers(arms, size=n_runs), greedy)
            r = true_q[rows, actions] + rng.normal(size=n_runs)
            n[rows, actions] += 1
            step = spec.get("alpha", None)
            step = step if step is not None else 1 / n[rows, actions]   # 样本平均
            q[rows, actions] += step * (r - q[rows, actions])
            rewards[t], optimal[t] = r.mean(), (actions == best).mean()
        results[name] = (rewards, optimal)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=2000)
    parser.add_argument("--steps", type=int, default=1000)
    args = parser.parse_args()
    results = run(args.runs, args.steps)
    pyplot = plt()
    fig, axes = pyplot.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for name, (rewards, optimal) in results.items():
        axes[0].plot(rewards, label=name, linewidth=1)
        axes[1].plot(optimal * 100, label=name, linewidth=1)
    axes[0].set(xlabel="step", ylabel="average reward", title="10-armed testbed")
    axes[1].set(xlabel="step", ylabel="% optimal action")
    axes[0].legend(fontsize=8)
    save(fig, "bandit_exploration")
    print("\n最后 100 步：平均奖励 / 最优动作比例")
    for name, (rewards, optimal) in results.items():
        print(f"  {name:26s} {rewards[-100:].mean():.3f} / {optimal[-100:].mean():.1%}")


if __name__ == "__main__":
    main()
