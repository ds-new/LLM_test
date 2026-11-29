"""训练前（随机 / 训练初期）与训练后（独立评估）效果对比图。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .config import ALGORITHMS, TABULAR


def _matplotlib():
    import os
    import platform

    os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).parent / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    if platform.system() == "Darwin":
        plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


ACTION_ARROWS = ("←", "↓", "→", "↑")
def discover_runs(directory):
    directory = Path(directory)
    if (directory / "summary.json").exists() and (directory / "config.json").exists():
        return [directory]
    runs = []
    for name in ALGORITHMS:
        candidate = directory / name
        if (candidate / "summary.json").exists():
            runs.append(candidate)
    for candidate in sorted(directory.iterdir()):
        if not candidate.is_dir() or candidate.name in ALGORITHMS:
            continue
        if (candidate / "summary.json").exists() and candidate not in runs:
            runs.append(candidate)
    return runs


def load_summary(run_dir):
    return json.loads((Path(run_dir) / "summary.json").read_text(encoding="utf-8"))


def load_episode_returns(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [float(row["return"]) for row in csv.DictReader(file)]


def plot_frozenlake_policy(ax, map_rows, policy, title):
    rows, cols = len(map_rows), len(map_rows[0])
    grid = np.zeros((rows, cols))
    for row in range(rows):
        for col in range(cols):
            ch = map_rows[row][col]
            grid[row, col] = {"S": 0.2, "F": 0.5, "H": 0.0, "G": 1.0}[ch]
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(np.arange(cols))
    ax.set_yticks(np.arange(rows))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.grid(which="major", color="white", linewidth=2)
    for row in range(rows):
        for col in range(cols):
            ch = map_rows[row][col]
            state = row * cols + col
            label = ch
            if ch in ("F", "S") and policy is not None:
                action = int(np.argmax(policy[state]))
                label = ACTION_ARROWS[action]
            ax.text(col, row, label, ha="center", va="center", fontsize=14, color="black")
    ax.set_title(title)


def plot_before_after_run(run_dir, output=None):
    plt = _matplotlib()
    run_dir = Path(run_dir)
    summary = load_summary(run_dir)
    config = summary["config"]
    algorithm = config["algorithm"]
    output = output or run_dir / "before_after.png"

    trained = summary["evaluation"]["returns"]
    random = summary["random_baseline"]["returns"]
    train_returns = load_episode_returns(run_dir / "train_episodes.csv")

    extra = 0
    has_map = (run_dir / "mdp.json").exists() and (run_dir / "model.npz").exists()
    if has_map and algorithm != "td":
        extra = 2
    elif has_map and algorithm == "td":
        extra = 2
    n_panels = 1 + (1 if train_returns else 0) + extra
    fig, axes = plt.subplots(1, n_panels, figsize=(4 * n_panels, 4), constrained_layout=True)
    if n_panels == 1:
        axes = [axes]

    labels = ["随机策略\n(评估)", "训练后\n(独立评估)"]
    axes[0].boxplot([random, trained], tick_labels=labels, showmeans=True)
    axes[0].set_ylabel("回合回报")
    axes[0].set_title(f"{algorithm}：评估对比")

    panel = 1
    if train_returns:
        window = max(1, len(train_returns) // 10)
        early = train_returns[:window]
        late = train_returns[-window:]
        axes[panel].boxplot([early, late], tick_labels=[f"前 {window} 回合", f"后 {window} 回合"], showmeans=True)
        axes[panel].set_ylabel("回合回报")
        axes[panel].set_title("训练过程：初期 vs 末期")
        panel += 1

    if has_map:
        mdp = json.loads((run_dir / "mdp.json").read_text(encoding="utf-8"))
        with np.load(run_dir / "model.npz", allow_pickle=False) as data:
            policy = data["policy"].copy() if "policy" in data.files else None
            values = data["values"].copy() if "values" in data.files else None
        if algorithm == "td":
            updates_path = run_dir / "train_updates.csv"
            if updates_path.exists() and panel < len(axes):
                with updates_path.open(encoding="utf-8") as file:
                    rows = list(csv.DictReader(file))
                rmse = [float(row["value_rmse"]) for row in rows]
                steps = [int(row["step"]) for row in rows]
                axes[panel].plot(steps, rmse, color="tab:orange")
                axes[panel].set(xlabel="环境步数", ylabel="value RMSE", title="TD(0)：价值误差下降")
                panel += 1
            if values is not None and panel < len(axes):
                grid = values.reshape(len(mdp["map"]), len(mdp["map"][0]))
                axes[panel].imshow(grid, cmap="viridis")
                axes[panel].set_title("训练后：状态价值 V(s)")
                for row, line in enumerate(mdp["map"]):
                    for col, ch in enumerate(line):
                        axes[panel].text(col, row, ch, ha="center", va="center", color="white", fontsize=10)
        elif policy is not None:
            uniform = np.full_like(policy, 1 / policy.shape[1])
            plot_frozenlake_policy(axes[panel], mdp["map"], uniform, "训练前：均匀随机（示意）")
            panel += 1
            plot_frozenlake_policy(axes[panel], mdp["map"], policy, "训练后：贪心策略")

    fig.suptitle(f"{algorithm} @ {summary['environment']}", fontsize=13)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def plot_before_after_suite(suite_dir, output=None):
    plt = _matplotlib()
    suite_dir = Path(suite_dir)
    summaries = [load_summary(path) for path in discover_runs(suite_dir)]
    if not summaries:
        raise FileNotFoundError(f"未找到含 summary.json 的运行目录: {suite_dir}")
    output = output or suite_dir / "compare_before_after.png"

    tabular = [s for s in summaries if s["environment"] == "FrozenLake-v1"]
    deep = [s for s in summaries if s["environment"] == "CartPole-v1"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)

    def grouped_bars(ax, items, ylabel, title):
        names, random_means, trained_means = [], [], []
        for summary in items:
            algo = summary["config"]["algorithm"]
            if algo == "td":
                continue
            names.append(algo)
            random_means.append(summary["random_baseline"]["mean_return"])
            trained_means.append(summary["evaluation"]["mean_return"])
        if not names:
            ax.axis("off")
            ax.text(0.5, 0.5, "（无控制类算法）", ha="center", va="center", transform=ax.transAxes)
            return
        x = np.arange(len(names))
        width = 0.35
        ax.bar(x - width / 2, random_means, width, label="训练前：随机策略", color="tab:gray")
        ax.bar(x + width / 2, trained_means, width, label="训练后：贪心 / 学到的策略", color="tab:blue")
        ax.set_xticks(x, names, rotation=20, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=8)

    grouped_bars(axes[0], tabular, "平均回报（≈ 成功率）", "FrozenLake：训练前后")
    grouped_bars(axes[1], deep, "平均回报（满分 500）", "CartPole：训练前后")

    td = next((s for s in tabular if s["config"]["algorithm"] == "td"), None)
    if td is not None:
        rmse = td.get("value_rmse")
        note = f"TD(0) 不优化策略；最终价值 RMSE={rmse:.4f}" if rmse is not None else "TD(0) 看 value RMSE"
        fig.text(0.5, 0.01, note, ha="center", fontsize=9)

    fig.savefig(output, dpi=150)
    plt.close(fig)

    run_dirs = discover_runs(suite_dir)
    curves = []
    for summary, run in zip(summaries, run_dirs):
        train_path = run / "train_episodes.csv"
        if train_path.exists():
            curves.append((summary["config"]["algorithm"], load_episode_returns(train_path)))
    if curves:
        learning_out = suite_dir / "compare_learning_curves.png"
        fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
        for name, returns in curves:
            steps = np.arange(1, len(returns) + 1)
            window = min(50, max(1, len(returns) // 20))
            if len(returns) >= window:
                smooth = np.convolve(returns, np.ones(window) / window, "valid")
                ax.plot(steps[window - 1 :], smooth, label=name)
        ax.set(xlabel="训练回合序号", ylabel=f"滑动平均回报 (窗口≤50)", title="各算法训练曲线（可横向比学习速度）")
        ax.legend(ncol=2, fontsize=8)
        fig.savefig(learning_out, dpi=150)
        plt.close(fig)
    plot_policy_updates(suite_dir, summaries, run_dirs)
    return output


def load_rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def plot_policy_updates(suite_dir, summaries, run_dirs):
    """PPO / TRPO 对比：按环境步数对齐的训练曲线 + 每次策略更新的真实 KL(π_old‖π_new)。

    只有记录了 kl 列的运行（新版 ppo.py / trpo.py）才会画右图；没有这类运行时不生成文件。
    """
    items = [(summary, run) for summary, run in zip(summaries, run_dirs)
             if summary["config"]["algorithm"] in ("ppo", "trpo")]
    kl_items = []
    for summary, run in items:
        rows = load_rows(run / "train_updates.csv")
        if rows and "kl" in rows[0]:
            kl_items.append((summary, rows))
    if not kl_items:
        return None
    plt = _matplotlib()
    multi_seed = len({summary["config"]["seed"] for summary, _ in items}) > 1

    def label(summary):
        config = summary["config"]
        return config["algorithm"] + (f" (seed {config['seed']})" if multi_seed else "")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    for summary, run in items:
        rows = load_rows(run / "train_episodes.csv")
        if not rows:
            continue
        steps = np.array([int(row["step"]) for row in rows])
        returns = np.array([float(row["return"]) for row in rows])
        window = min(20, len(returns))
        axes[0].plot(steps[window - 1:], np.convolve(returns, np.ones(window) / window, "valid"),
                     label=label(summary))
    axes[0].set(xlabel="环境步数", ylabel="最近 20 回合平均回报", title="PPO vs TRPO：按环境步数对齐的训练曲线")
    axes[0].legend(fontsize=8)
    limits = set()
    for summary, rows in kl_items:
        kl = np.array([float(row["kl"]) for row in rows])
        axes[1].plot([int(row["step"]) for row in rows], np.where(kl > 0, kl, np.nan), marker=".",
                     label=label(summary))     # TRPO 被线搜索整步拒绝的更新 kl=0，画成空缺
        if summary["config"]["algorithm"] == "trpo":
            limits.add(summary["config"]["max_kl"])
    for limit in sorted(limits):
        axes[1].axhline(limit, color="gray", linestyle=":", label=f"TRPO max_kl = {limit:g}")
    axes[1].set(yscale="log", xlabel="环境步数", ylabel="KL(π_old‖π_new)",
                title="每次策略更新的真实 KL：TRPO 有硬上限，PPO 没有")
    axes[1].legend(fontsize=8)
    output = Path(suite_dir) / "compare_policy_updates.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


# ---------------------------------------------------------------- 损失分解：每种算法的损失由哪几部分组成，各部分怎么变
#
# 每个面板 = (标题, [(train_updates.csv 的列名, 图例, 系数)], 选项)。系数把记录值换成"进入总损失的那一项"，
# 例如 PPO 的价值项画 0.5·value_loss；写成 "-entropy_coef" 表示乘以 −config["entropy_coef"]。
# 选项：log=True 用对数纵轴（≤0 的点不画）；symlog=阈值 用对称对数纵轴（能画出 0）；
#       hline="max_kl" 画一条 config 中该值的参考线。
def _td_panels(bootstrap, estimate, extra):
    return [("损失 ½δ²，δ = 目标 − 估计", [("loss", "½δ²", 1)], {}),
            (f"目标 = r + {bootstrap}", [("target_reward", "r", 1), ("target_bootstrap", bootstrap, 1),
                                         ("estimate", f"估计 {estimate}", 1)], {})] + extra


LOSS_PANELS = {
    "dp": [("Bellman 残差 max|TV − V|", [("bellman_residual", "残差", 1)], {"symlog": 1e-12})],
    "mc": [("损失 ½(G − Q)²", [("loss", "½(G − Q)²", 1)], {}),
           ("目标 G 与估计 Q(s,a)", [("target", "目标 G（整回合回报）", 1), ("estimate", "估计 Q(s,a)", 1)], {}),
           ("探索 ε", [("epsilon", "ε", 1)], {})],
    "td": _td_panels("γV(s')", "V(s)", [("与真值 V^π 的 RMSE", [("value_rmse", "RMSE", 1)], {})]),
    "sarsa": _td_panels("γQ(s',a')", "Q(s,a)", [("探索 ε", [("epsilon", "ε", 1)], {})]),
    "q-learning": _td_panels("γ·max Q(s',·)", "Q(s,a)", [("探索 ε", [("epsilon", "ε", 1)], {})]),
    "dqn": [("Huber(Q − y)", [("loss", "Huber 损失", 1)], {"log": True}),
            ("目标 y = r + γ·max Q_target(s')", [("target_reward", "r", 1), ("target_bootstrap", "γ·max Q_target(s')", 1),
                                                ("estimate", "估计 Q(s,a)", 1)], {}),
            ("|δ| 与 Huber 线性区", [("td_abs", "|Q − y| 均值", 1), ("huber_linear_frac", "|δ|>1 的比例", 1)], {}),
            ("梯度范数（裁剪前，上限 10）", [("grad_norm", "‖g‖", 1)], {"log": True}),
            ("探索 ε", [("epsilon", "ε", 1)], {})],
    "policy-gradient": [("损失 −Σ γᵗ·log π·(G−b) / 回合数", [("loss", "loss", 1)], {}),
                        ("log π(a|s) 均值", [("log_prob", "log π", 1)], {}),
                        ("权重 γᵗ·(G−b) 均值", [("return_weight", "γᵗ(G−b)", 1)], {}),
                        ("熵 H（不在损失里）", [("entropy", "H", 1)], {}),
                        ("梯度范数（裁剪前，上限 1）", [("grad_norm", "‖g‖", 1)], {"log": True})],
    "ppo": [("总损失", [("loss", "policy + 0.5·value − c·H", 1)], {}),
            ("策略项 −min(ρA, clip(ρ)A)", [("policy_loss", "policy_loss", 1)], {}),
            ("价值项 0.5·MSE(V, R)", [("value_loss", "0.5·value_loss", .5)], {}),
            ("熵项 −c·H", [("entropy", "−c·H", "-entropy_coef")], {}),
            ("KL(π_old‖π_new)", [("kl", "精确 KL（整轮更新后）", 1), ("approx_kl", "approx_kl（k3，更新中）", 1)],
             {"log": True}),
            ("clip 比例（梯度被置 0 的样本）", [("clip_frac", "clip_frac", 1)], {})],
    "trpo": [("替代目标提升 ΔL", [("surrogate_gain", "实际", 1), ("expected_gain", "一阶预测 gᵀΔ", 1)], {}),
             ("KL(π_old‖π_new)，约束 ≤ max_kl", [("kl", "KL", 1)], {"log": True, "hline": "max_kl"}),
             ("线搜索接受的步长比例", [("step_fraction", "比例", 1)], {}),
             ("critic 损失 0.5·MSE(V, R)", [("loss", "critic", 1)], {}),
             ("熵 H（不在目标里）", [("entropy", "H", 1)], {})],
}

# llm_rl：actor_loss = pg_loss + kl_term + entropy_term（同一组聚合权重）；PPO 的 KL 放在奖励里，critic 单独训练。
LLM_LOSS_PANELS = [
    ("actor 总损失", [("actor_loss", "pg + kl + entropy", 1)], {}),
    ("策略梯度项 −min(ρA, clip(ρ)A)", [("pg_loss", "pg_loss", 1)], {}),
    ("KL 项", [("kl_term", "损失中的 β·KL", 1), ("kl_reward", "PPO：奖励中的 −β·KL", 1)], {}),
    ("熵 H（entropy_coef=0 时不进损失）", [("entropy", "H", 1)], {}),
    ("critic 损失 0.5·MSE（仅 PPO）", [("critic_loss", "critic", 1)], {}),
    ("clip 比例", [("clip_frac", "clip_frac", 1)], {}),
]


def _series(records, key):
    xs, ys = [], []
    for row in records:
        value = row.get(key)
        if value is None or value == "":
            continue
        xs.append(float(row["step"]))
        ys.append(float(value))
    return np.asarray(xs), np.asarray(ys)


def _draw_series(ax, x, y, label, color=None):
    """点少时画折线；点多（如 DQN 每 4 步一次更新）时画淡色原始值 + 滑动平均。"""
    if len(y) > 300:
        window = max(5, len(y) // 60)
        line, = ax.plot(x, y, color=color, alpha=.2, linewidth=.6)
        smooth = np.convolve(np.nan_to_num(y), np.ones(window) / window, "valid")
        ax.plot(x[window - 1:], smooth, color=line.get_color(), linewidth=1.4, label=label)
    else:
        ax.plot(x, y, color=color, linewidth=1.3, marker="." if len(y) <= 120 else None, markersize=3, label=label)


def plot_loss_rows(rows, output, title=None):
    """画"损失分解"总图：每行一个算法，第一列是训练回报，其后每列是损失的一个组成部分。

    rows: [{"name": 行标题, "xlabel": 横轴名, "updates": [{"step": ..., 列名: 值}], "episodes": [(step, return)] 或 None,
            "panels": LOSS_PANELS[...] 之类, "config": dict}]
    """
    plt = _matplotlib()
    ncols = 1 + max(len(row["panels"]) for row in rows)
    fig, axes = plt.subplots(len(rows), ncols, figsize=(3.3 * ncols, 2.55 * len(rows)), squeeze=False,
                             constrained_layout=True)
    for r, row in enumerate(rows):
        ax = axes[r, 0]
        episodes = np.asarray(row.get("episodes") or [], dtype=float).reshape(-1, 2)
        if len(episodes):
            window = min(len(episodes), max(20, len(episodes) // 100))    # 回合很多（如 FrozenLake）时加宽窗口
            smooth = np.convolve(episodes[:, 1], np.ones(window) / window, "valid")
            if len(episodes) <= 2000:
                ax.plot(episodes[:, 0], episodes[:, 1], color="tab:gray", alpha=.25, linewidth=.6)
            ax.plot(episodes[window - 1:, 0], smooth, color="k", linewidth=1.4)
            ax.set_title(row.get("return_title", "训练回报（最近 {window} 回合平均）").format(window=window), fontsize=9)
        else:
            ax.text(.5, .5, row.get("no_return_text", "（无训练回合）"), ha="center", va="center",
                    transform=ax.transAxes, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        ax.set_ylabel(row["name"], fontsize=12, fontweight="bold")
        ax.set_xlabel(row["xlabel"], fontsize=8)
        ax.tick_params(labelsize=7)
        for c in range(1, ncols):
            ax = axes[r, c]
            if c > len(row["panels"]):
                ax.axis("off")
                continue
            panel_title, series, options = row["panels"][c - 1]
            drawn = 0
            for key, label, coef in series:
                x, y = _series(row["updates"], key)
                if not len(y):
                    continue
                if isinstance(coef, str):          # 例如 "-entropy_coef"
                    sign = -1. if coef.startswith("-") else 1.
                    coef = sign * float(row["config"].get(coef.lstrip("-"), 0.))
                y = coef * y
                if options.get("log"):
                    y = np.where(y > 0, y, np.nan)
                _draw_series(ax, x, y, label)
                drawn += 1
            limit = options.get("hline")
            if limit and limit in row["config"]:
                ax.axhline(row["config"][limit], color="gray", linestyle=":", linewidth=1,
                           label=f"{limit} = {row['config'][limit]:g}")
            if options.get("log") and drawn:
                ax.set_yscale("log")
            if options.get("symlog") and drawn:
                ax.set_yscale("symlog", linthresh=options["symlog"])
            if not drawn:
                ax.text(.5, .5, "（本次运行没有这一项）", ha="center", va="center", transform=ax.transAxes, fontsize=8)
                ax.set_xticks([])
                ax.set_yticks([])
            elif drawn > 1 or limit:
                ax.legend(fontsize=6.5)
            if drawn and not options.get("log") and not options.get("symlog"):
                ax.axhline(0, color="gray", linewidth=.5, alpha=.5)
            ax.set_title(panel_title, fontsize=9)
            ax.set_xlabel(row["xlabel"], fontsize=8)
            ax.tick_params(labelsize=7)
    if title:
        fig.suptitle(title, fontsize=13)
    fig.savefig(output, dpi=110)
    plt.close(fig)
    return Path(output)


def _run_loss_row(run_dir):
    run_dir = Path(run_dir)
    summary = load_summary(run_dir)
    config = summary["config"]
    algorithm = config["algorithm"]
    episodes = [(int(row["step"]), float(row["return"])) for row in load_rows(run_dir / "train_episodes.csv")]
    label = algorithm if not config.get("seed") else f"{algorithm} (seed {config['seed']})"
    row = {"name": label, "updates": load_rows(run_dir / "train_updates.csv"), "episodes": episodes,
           "panels": LOSS_PANELS[algorithm], "config": config,
           "xlabel": "DP 迭代次数" if algorithm == "dp" else "环境步数",
           "no_return_text": "DP 直接用转移模型，\n没有训练回合"}
    if algorithm == "td":
        row["return_title"] = "被评估的随机策略：成功率（最近 {window} 回合）"
    elif summary["environment"] == "FrozenLake-v1":
        row["return_title"] = "成功率（最近 {window} 回合平均）"
    return row


def plot_loss_components(run_dir, output=None):
    """单次运行的损失分解图 loss_components.png（训练结束时由 train.py 自动生成）。"""
    row = _run_loss_row(run_dir)
    return plot_loss_rows([row], output or Path(run_dir) / "loss_components.png",
                          title=f"{row['name']}：损失的各个组成部分")


def plot_suite_loss_components(suite_dir, output=None):
    """整套 benchmark 的损失分解总图：每种算法一行（多种子时取该算法的第一个运行）。"""
    rows, seen = [], set()
    for run in discover_runs(suite_dir):
        algorithm = load_summary(run)["config"]["algorithm"]
        if algorithm in seen or not (run / "train_updates.csv").exists():
            continue
        seen.add(algorithm)
        rows.append(_run_loss_row(run))
    if not rows:
        return None
    rows.sort(key=lambda row: ALGORITHMS.index(row["config"]["algorithm"]))
    return plot_loss_rows(rows, output or Path(suite_dir) / "compare_loss_components.png",
                          title="每种算法的损失由哪些部分组成、训练中怎么变")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, help="benchmark 目录，如 runs/benchmark_seed0")
    parser.add_argument("--run", type=Path, help="单次运行目录，如 runs/benchmark_seed0/ppo")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.suite and not args.run:
        parser.error("请指定 --suite 或 --run")
    if args.suite:
        path = plot_before_after_suite(args.suite, args.output)
        print(f"Suite comparison: {path}")
        print(f"Learning curves: {Path(args.suite) / 'compare_learning_curves.png'}")
        if (Path(args.suite) / "compare_policy_updates.png").exists():
            print(f"PPO vs TRPO updates: {Path(args.suite) / 'compare_policy_updates.png'}")
        loss_path = plot_suite_loss_components(args.suite)
        if loss_path:
            print(f"Loss components: {loss_path}")
    if args.run:
        path = plot_before_after_run(args.run, args.output if not args.suite else None)
        print(f"Run comparison: {path}")
        if (Path(args.run) / "train_updates.csv").exists():
            print(f"Loss components: {plot_loss_components(args.run)}")


if __name__ == "__main__":
    main()
