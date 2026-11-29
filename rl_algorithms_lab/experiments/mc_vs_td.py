"""实验 1：MC 与 TD(0) 的偏差-方差权衡（Sutton & Barto 例 6.2，5 状态随机游走）。

    python -m rl_algorithms_lab.experiments.mc_vs_td

状态 A–E 排成一行，从 C 出发，每步等概率向左/右；从 E 右出得 1，其余奖励 0。
在 γ=1 时真实价值为 1/6, 2/6, ..., 5/6。两种方法都用常数步长 α，从 V=0.5 开始。
TD 更新直接调用工程中的 algorithms/td.py::td_update。

你应该看到：
- TD(0) 的 RMSE 下降得比 MC 快：TD 目标 r + V(s') 方差小（只含一步随机性）；
- α 越大，前期越快，但后期 RMSE 平台越高（常数步长 = 噪声永远不完全平均掉）；
- MC 目标 G_t 无偏但方差大，需要更小的 α。
思考：GAE 的 λ 正是在这两端之间插值——λ=0 是 TD，λ=1 是 MC。
"""
import argparse

import numpy as np

from ..algorithms.td import td_update
from ._common import plt, save

TRUE_VALUES = np.arange(1, 6) / 6


def episode(rng):
    """返回 [(s, r, s_next, terminated)]，内部状态 1..5，0 与 6 为终止。"""
    s, steps = 3, []
    while True:
        s_next = s + (1 if rng.random() < .5 else -1)
        terminated = s_next in (0, 6)
        steps.append((s, float(s_next == 6), s_next, terminated))
        if terminated:
            return steps
        s = s_next


def rmse_curve(method, alpha, n_episodes, n_runs, seed):
    rng = np.random.default_rng(seed)
    curves = np.zeros((n_runs, n_episodes + 1))
    for run in range(n_runs):
        V = np.full(7, .5)
        V[0] = V[6] = 0.
        curves[run, 0] = np.sqrt(np.mean((V[1:6] - TRUE_VALUES) ** 2))
        for k in range(n_episodes):
            steps = episode(rng)
            if method == "TD(0)":
                for s, r, s_next, terminated in steps:
                    td_update(V, s, r, s_next, terminated, alpha, gamma=1.)
            else:  # 常数步长 every-visit MC；奖励只在最后，G_t 就是最终奖励
                G = steps[-1][1]
                for s, *_ in steps:
                    V[s] += alpha * (G - V[s])
            curves[run, k + 1] = np.sqrt(np.mean((V[1:6] - TRUE_VALUES) ** 2))
    return curves.mean(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--runs", type=int, default=100)
    args = parser.parse_args()
    pyplot = plt()
    fig, ax = pyplot.subplots(figsize=(7, 4.5), constrained_layout=True)
    print("最后一回合的平均 RMSE：")
    for method, alphas, style in (("TD(0)", (.05, .1, .15), "-"), ("MC", (.01, .02, .03, .04), "--")):
        for alpha in alphas:
            curve = rmse_curve(method, alpha, args.episodes, args.runs, seed=1)
            ax.plot(curve, style, label=f"{method} α={alpha}")
            print(f"  {method:5s} α={alpha:<5} {curve[-1]:.4f}")
    ax.set(xlabel="episodes", ylabel="RMS error (avg over runs)", title="Random walk: TD(0) vs MC")
    ax.legend(fontsize=8)
    save(fig, "mc_vs_td")


if __name__ == "__main__":
    main()
