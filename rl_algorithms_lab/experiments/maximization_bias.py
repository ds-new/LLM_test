"""实验 3：最大化偏差与 Double Q-learning（Sutton & Barto 例 6.7）——Double DQN 的由来。

    python -m rl_algorithms_lab.experiments.maximization_bias

状态 A 有两个动作：右 → 直接终止，奖励 0；左 → 到状态 B，奖励 0。
B 有 10 个动作，每个都终止，奖励 ~ N(-0.1, 1)。所以"向左"的真实期望是 -0.1，最优是一直向右。
ε=0.1 时最优策略选左的比例是 5%。

你应该看到：
- Q-learning 早期大量向左：max_b Q(B,b) 是 10 个噪声估计的最大值，期望明显 > -0.1（过估计）；
- Double Q-learning 用一张表选动作、另一张表估值，选择噪声和估值噪声独立，偏差消失，很快接近 5%。
思考：DQN 里 max 作用在神经网络输出上，误差更大更相关，所以 Double DQN 在 Atari 上收益明显。
本工程的 DQN 可以用 --double-dqn 打开对应改动。
"""
import argparse

import numpy as np

from ._common import plt, save

N_B_ACTIONS = 10
LEFT, RIGHT = 0, 1


def eps_greedy(q_row, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(len(q_row)))
    return int(rng.choice(np.flatnonzero(q_row == q_row.max())))


def run(method, episodes, eps, alpha, rng):
    # 状态 0 = A（2 个动作），状态 1 = B（10 个动作）；用两个数组分别存
    qa = [np.zeros(2), np.zeros(2)]
    qb = [np.zeros(N_B_ACTIONS), np.zeros(N_B_ACTIONS)]
    went_left = np.zeros(episodes)
    for k in range(episodes):
        q_a_behavior = qa[0] + qa[1] if method == "Double Q-learning" else qa[0]
        a = eps_greedy(q_a_behavior, eps, rng)
        went_left[k] = a == LEFT
        if a == RIGHT:
            i = int(rng.integers(2)) if method == "Double Q-learning" else 0
            qa[i][RIGHT] += alpha * (0. - qa[i][RIGHT])
            continue
        # A --左--> B，奖励 0，未终止
        if method == "Double Q-learning":
            i = int(rng.integers(2))           # 随机选更新哪张表
            best = int(np.argmax(qb[i]))        # 用表 i 选动作
            target = 0. + qb[1 - i][best]       # 用另一张表估值
            qa[i][LEFT] += alpha * (target - qa[i][LEFT])
        else:
            qa[0][LEFT] += alpha * (0. + qb[0].max() - qa[0][LEFT])
        q_b_behavior = qb[0] + qb[1] if method == "Double Q-learning" else qb[0]
        b = eps_greedy(q_b_behavior, eps, rng)
        reward = rng.normal(-.1, 1.)
        i = int(rng.integers(2)) if method == "Double Q-learning" else 0
        qb[i][b] += alpha * (reward - qb[i][b])
    return went_left


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--runs", type=int, default=2000)
    args = parser.parse_args()
    pyplot = plt()
    fig, ax = pyplot.subplots(figsize=(7, 4.5), constrained_layout=True)
    print("从 A 向左的比例（前 20 回合 / 最后 50 回合）：")
    for method in ("Q-learning", "Double Q-learning"):
        rng = np.random.default_rng(0)
        curve = np.mean([run(method, args.episodes, .1, .1, rng) for _ in range(args.runs)], 0)
        ax.plot(curve * 100, label=method)
        print(f"  {method:18s} {curve[:20].mean():.1%} / {curve[-50:].mean():.1%}")
    ax.axhline(5, color="gray", linestyle="--", label="optimal (eps=0.1): 5%")
    ax.set(xlabel="episode", ylabel="% left actions from A", title="Maximization bias")
    ax.legend()
    save(fig, "maximization_bias")


if __name__ == "__main__":
    main()
