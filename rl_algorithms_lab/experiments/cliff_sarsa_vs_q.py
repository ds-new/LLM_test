"""实验 2：悬崖行走——on-policy（SARSA）与 off-policy（Q-learning）的本质区别（例 6.6）。

    python -m rl_algorithms_lab.experiments.cliff_sarsa_vs_q

4×12 网格，起点左下、终点右下，中间底边是悬崖：掉下去奖励 -100 并回到起点，其余每步 -1。
固定 ε=0.1（不衰减），α=0.5，γ=1。更新函数直接调用工程中的
algorithms/sarsa.py::sarsa_update 与 algorithms/q_learning.py::q_learning_update。

你应该看到：
- Q-learning 学到贴着悬崖的最短路（13 步），但因为行为策略仍有 10% 随机动作，
  训练中经常掉崖，**在线回报更差**；
- SARSA 的目标包含真实的探索动作，所以学到"考虑到自己会手滑"的远离悬崖的路（17 步以上，
  α 较大时路径会抖动），在线回报更好；
- Expected SARSA 介于两者之间、方差更小。
思考：Q-learning 学的是"目标策略 = 贪心"的价值，SARSA 学的是"行为策略 = ε-greedy"的价值。
若 ε 逐渐衰减到 0，两者会收敛到同一条路吗？（试 --decay）
"""
import argparse

import numpy as np

from ..algorithms.q_learning import q_learning_update
from ..algorithms.sarsa import sarsa_update
from ._common import plt, save, smooth

ROWS, COLS = 4, 12
START, GOAL = (3, 0), (3, 11)
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))   # 上 右 下 左
ARROWS = "↑→↓←"


def to_index(cell):
    return cell[0] * COLS + cell[1]


def step(state, action):
    r, c = divmod(state, COLS)
    dr, dc = MOVES[action]
    r, c = min(max(r + dr, 0), ROWS - 1), min(max(c + dc, 0), COLS - 1)
    if r == 3 and 0 < c < 11:          # 悬崖
        return to_index(START), -100., False
    nxt = to_index((r, c))
    return nxt, -1., nxt == to_index(GOAL)


def eps_greedy(q_row, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(4))
    return int(rng.choice(np.flatnonzero(q_row == q_row.max())))


def train(method, episodes, eps, alpha, rng, decay=False):
    q = np.zeros((ROWS * COLS, 4))
    returns = np.zeros(episodes)
    for k in range(episodes):
        e = eps * (1 - k / episodes) if decay else eps
        s, total = to_index(START), 0.
        a = eps_greedy(q[s], e, rng)
        for _ in range(10000):
            s2, r, done = step(s, a)
            total += r
            a2 = eps_greedy(q[s2], e, rng)
            if method == "SARSA":
                sarsa_update(q, s, a, r, s2, a2, done, alpha, gamma=1.)
            elif method == "Q-learning":
                q_learning_update(q, s, a, r, s2, done, alpha, gamma=1.)
            else:  # Expected SARSA
                best = q[s2] == q[s2].max()
                probs = e / 4 + (1 - e) * best / best.sum()
                target = r + (not done) * float(probs @ q[s2])
                q[s, a] += alpha * (target - q[s, a])
            s, a = s2, a2
            if done:
                break
        returns[k] = total
    return q, returns


def greedy_path(q):
    s, path = to_index(START), [to_index(START)]
    for _ in range(ROWS * COLS * 2):
        s, _, done = step(s, int(q[s].argmax()))
        path.append(s)
        if done:
            return path
    return path  # 没到终点：贪心策略还在兜圈子


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--epsilon", type=float, default=.1)
    parser.add_argument("--alpha", type=float, default=.5)
    parser.add_argument("--decay", action="store_true", help="ε 线性衰减到 0")
    args = parser.parse_args()
    methods = ("SARSA", "Q-learning", "Expected SARSA")
    pyplot = plt()
    fig, axes = pyplot.subplots(1, 2, figsize=(14, 4.5), constrained_layout=True,
                                gridspec_kw={"width_ratios": [1, 1.3]})
    paths = {}
    print("训练期间最后 100 回合的平均在线回报 / 贪心路径步数：")
    for method in methods:
        rng = np.random.default_rng(0)
        curves, last_q = [], None
        for _ in range(args.runs):
            last_q, returns = train(method, args.episodes, args.epsilon, args.alpha, rng, args.decay)
            curves.append(returns)
        mean = np.mean(curves, 0)
        axes[0].plot(smooth(mean, 10), label=method)
        paths[method] = greedy_path(last_q)
        print(f"  {method:15s} {mean[-100:].mean():8.2f} / {len(paths[method]) - 1} 步")
    axes[0].set(xlabel="episode", ylabel="sum of rewards during episode (online)",
                title=f"Cliff walking, eps={args.epsilon}" + (" (decaying)" if args.decay else ""),
                ylim=(-100, 0))
    axes[0].legend()
    grid = np.zeros((ROWS, COLS))
    grid[3, 1:11] = -1
    axes[1].imshow(grid, cmap="Reds_r", vmin=-1.5, vmax=0)
    offsets = {"SARSA": -.15, "Q-learning": .15, "Expected SARSA": 0.}
    for method, path in paths.items():
        rows, cols = np.divmod(np.array(path), COLS)
        axes[1].plot(cols, rows + offsets[method], marker="o", markersize=3, label=method)
    axes[1].set(title="Greedy path after training (red = cliff)", xticks=range(COLS), yticks=range(ROWS))
    axes[1].legend(loc="upper left", fontsize=8)
    save(fig, "cliff_sarsa_vs_q" + ("_decay" if args.decay else ""))


if __name__ == "__main__":
    main()
