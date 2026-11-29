"""实验 5：把 PPO-Clip 目标和三种 KL 估计器画出来。

    python -m rl_algorithms_lab.experiments.ppo_clip_and_kl

左图：单个样本的 PPO 目标随 ratio = π_new/π_old 的变化（A>0 与 A<0）。
  - 平的部分梯度为 0：A>0 时 ratio 已超过 1+ε，就不再推高；A<0 时低于 1-ε 就不再压低。
  - 注意 min 只"裁掉有利的一侧"：A>0 且 ratio 很小时目标仍随 ratio 线性变化——走坏了会被拉回。
中图：k1 / k2 / k3 作为 x = log(π_ref/π) 的函数。k3 = e^x - x - 1 ≥ 0，且在 0 附近 ≈ x²/2。
右图：从真实分布采样，比较 k1 与 k3 的逐样本分布——两者均值都等于 KL，但 k3 非负、方差小得多。
  试 --spread 1.0：两个分布差得远时 k3 的 eˣ 项会出现大值，优势缩小——
  这也是实践中会对 k3 截断（如 verl 的 low_var_kl 限制在 [-10, 10]）的原因。
"""
import argparse

import numpy as np

from ._common import plt, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spread", type=float, default=.4, help="参考分布偏离程度")
    args = parser.parse_args()
    pyplot = plt()
    fig, axes = pyplot.subplots(1, 3, figsize=(16, 4.3), constrained_layout=True)
    eps = .2
    ratio = np.linspace(0, 2, 401)
    for adv, color in ((1., "tab:blue"), (-1., "tab:red")):
        clipped = np.minimum(ratio * adv, np.clip(ratio, 1 - eps, 1 + eps) * adv)
        axes[0].plot(ratio, ratio * adv, ":", color=color, alpha=.6, label=f"unclipped r·A, A={adv:+.0f}")
        axes[0].plot(ratio, clipped, color=color, linewidth=2, label=f"PPO-Clip, A={adv:+.0f}")
    for x in (1 - eps, 1 + eps):
        axes[0].axvline(x, color="gray", linewidth=.8, linestyle="--")
    axes[0].set(xlabel="ratio = π_new / π_old", ylabel="objective (maximize)", title="PPO-Clip, ε=0.2")
    axes[0].legend(fontsize=8)

    x = np.linspace(-3, 3, 400)
    axes[1].plot(x, -x, label="k1 = -x")
    axes[1].plot(x, x ** 2 / 2, label="k2 = x²/2")
    axes[1].plot(x, np.exp(x) - x - 1, label="k3 = eˣ - x - 1")
    axes[1].axhline(0, color="gray", linewidth=.8)
    axes[1].set(xlabel="x = log π_ref(a) - log π(a)", ylabel="per-sample estimate", ylim=(-3, 6),
                title="KL estimators")
    axes[1].legend()

    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(50) * .5)
    q = p * np.exp(rng.normal(size=50) * args.spread)      # 与 p 接近的参考分布
    q /= q.sum()
    samples = rng.choice(50, size=100000, p=p)
    log_ratio = np.log(q[samples]) - np.log(p[samples])
    k1, k3 = -log_ratio, np.exp(log_ratio) - log_ratio - 1
    true_kl = float(np.sum(p * np.log(p / q)))
    bins = np.linspace(-1, 1.5, 100)
    axes[2].hist(k1, bins=bins, alpha=.5, density=True, label=f"k1: mean {k1.mean():.3f}, std {k1.std():.3f}")
    axes[2].hist(k3, bins=bins, alpha=.5, density=True, label=f"k3: mean {k3.mean():.3f}, std {k3.std():.3f}")
    axes[2].axvline(true_kl, color="k", linestyle="--", label=f"true KL = {true_kl:.3f}")
    axes[2].set(xlabel="per-sample value", ylabel="density", title="k1 vs k3 (samples from π)")
    axes[2].legend(fontsize=8)
    save(fig, "ppo_clip_and_kl")
    print(f"真实 KL={true_kl:.4f}；k1 均值 {k1.mean():.4f} 标准差 {k1.std():.4f}；"
          f"k3 均值 {k3.mean():.4f} 标准差 {k3.std():.4f}")


if __name__ == "__main__":
    main()
