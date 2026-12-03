"""每个算法卡在哪：九种算法各自"学不动 / 学崩"的曲线，以及下一个算法改了什么之后的曲线。

    python -m rl_algorithms_lab.experiments.failure_modes                  # 三张图，约 4 分钟（2 核 Xeon）
    python -m rl_algorithms_lab.experiments.failure_modes --only tabular   # 只画 DP / MC / TD(0)，约 30 秒
    python -m rl_algorithms_lab.experiments.failure_modes --only control   # 只画 SARSA / Q-learning / DQN
    python -m rl_algorithms_lab.experiments.failure_modes --only policy    # 只画 REINFORCE / Actor-Critic / PPO
    python -m rl_algorithms_lab.experiments.failure_modes --seeds 0 1 2 3 4

只依赖 numpy + matplotlib。每张图 2 行 × 3 列，一列一个算法：
  上排是"失败的样子"（回报、成功率这类你关心的量），下排是"从内部看原因"（同一批运行里的内部量）。
  红色 / 黄色是这个算法卡住的做法，蓝色是下一个算法的改法；线是各次运行的中位数，色带是最小–最大。

  failure_modes_tabular.png
    DP        拿到的模型是错的（以为不打滑，其实打滑）：DP 照样收敛，策略在真实环境里几乎走不到终点
    MC        要等回合结束才更新：悬崖行走里第 2 个回合就在兜圈子，2 万步只完成 1 个回合
    TD(0)     只评估、不改进：V 学得再准，被评估的随机策略还是随机策略
  failure_modes_control.png
    SARSA     学到的是"带着探索"的策略的价值：ε 不降到 0，贪心路径停在 17 步，到不了最短的 13 步
    Q-learning 表格不泛化：格子粗了分不清状态，细了每个格子都要单独学
    DQN       去掉目标网络：Q 估计涨到 10⁷（上限是 100），回报掉到比随机策略还低
  failure_modes_policy.png
    REINFORCE 不减 baseline：所有回报都是正的，采到什么动作就强化什么，策略塌成确定性的
    Actor-Critic 每批数据只用一次学不动；不加限制地重复用，冲到高分后崩掉
    PPO       clip 不是硬约束：步长过大时一次更新的 KL 超过 10，策略变成确定性的，再也回不来

表格部分直接调用 algorithms/ 下的更新函数；CartPole 部分复用实验 6、7 的 numpy 实现（与 torch 版同超参）。
先预测再看：每一列先只看标题，写下你预期红线长什么样、下排的内部量会怎么变，再对照图。
"""
import argparse
import time
import warnings
from types import SimpleNamespace

import numpy as np

from ..algorithms.dp import action_values, evaluate_policy, value_iteration
from ..algorithms.mc import first_visit_update
from ..algorithms.q_learning import q_learning_update
from ..algorithms.sarsa import sarsa_update
from ..tabular_train import epsilon_greedy
from . import cliff_sarsa_vs_q as cliff
from ._common import plt, save
from .loss_anatomy import FrozenLake, run_dqn, run_reinforce, run_tabular
from .trpo_vs_ppo import CartPole, Settings, curve_on_grid
from .trpo_vs_ppo import run as run_actor_critic

RED, BLUE, YELLOW, GREEN, GRAY = "#ec4647", "#257de0", "#f2a600", "#008a17", "#666666"
CJK_FONTS = ("PingFang SC", "Hiragino Sans GB", "Heiti SC", "Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
             "Source Han Sans SC", "WenQuanYi Zen Hei", "Noto Sans CJK JP", "Arial Unicode MS")
NO_CLIP = 1e9          # clip_ratio 取这么大时，ppo_update 里永远不会裁剪


# ---------------------------------------------------------------- DP：模型是错的

def slippery_model(lake):
    """gymnasium FrozenLake is_slippery=True：实际方向在"想走的方向及其左右两侧"里等概率三选一。"""
    return {s: {a: [(1 / 3, *lake.transition(s, b)) for b in ((a - 1) % 4, a, (a + 1) % 4)] for a in range(4)}
            for s in range(16)}


def reach_probability(model, actions, horizon=100):
    """按确定性策略 actions 行动，horizon 步内到达终点的概率（按 model 精确计算，没有采样）。"""
    transition, reward = np.zeros((16, 16)), np.zeros(16)
    for state in range(16):
        for probability, next_state, r, terminated in model[state][actions[state]]:
            reward[state] += probability * r
            if not terminated:
                transition[state, next_state] += probability
    dist, total = np.eye(16)[0], 0.
    for _ in range(horizon):
        total += float(dist @ reward)
        dist = dist @ transition
    return total


def dp_with_wrong_model(gamma=.99):
    """DP 手里的模型是"不打滑"的，真实环境打滑。记录每次扫描后：Bellman 残差、DP 自己算出的成功率、真实成功率。"""
    lake = FrozenLake()
    assumed, real = lake.model(), slippery_model(lake)
    values, rows = np.zeros(16), []
    for sweep in range(1, 1000):
        updated = action_values(assumed, values, 4, gamma).max(1)
        residual, values = float(np.max(np.abs(updated - values))), updated
        policy = action_values(assumed, values, 4, gamma).argmax(1)
        rows.append({"sweep": sweep, "residual": residual, "believed": reach_probability(assumed, policy),
                     "real": reach_probability(real, policy)})
        if residual < 1e-10:
            break
    optimal = reach_probability(real, value_iteration(real, 16, 4, gamma)[1])
    return {"rows": rows, "optimal": optimal, "real_model": real}


def mc_control_on_real_env(seed, episodes, real, gamma=.99, checkpoints=60):
    """下一步的改法：不要模型，在真实（打滑）环境里采样完整回合，做首次访问 MC 控制。返回 (回合数, 贪心策略的真实成功率)。"""
    lake, rng = FrozenLake(), np.random.default_rng(seed)
    q, counts, curve = np.zeros((16, 4)), np.zeros((16, 4), dtype=np.int64), []
    every = max(1, episodes // checkpoints)
    for episode in range(episodes):
        epsilon = .05 + .95 * max(0., 1 - episode / max(1, episodes * .8))      # 与 tabular_train 相同的 ε 日程
        state, trajectory = 0, []
        for _ in range(100):
            action = epsilon_greedy(q[state], epsilon, rng)
            next_state, reward, terminated = lake.transition(state, (action + int(rng.integers(-1, 2))) % 4)
            trajectory.append((state, action, reward))
            state = next_state
            if terminated:
                break
        first_visit_update(q, counts, trajectory, gamma)
        if (episode + 1) % every == 0:
            curve.append((episode + 1, reach_probability(real, q.argmax(1))))
    return np.array(curve)


# ---------------------------------------------------------------- MC：要等回合结束（悬崖行走）

def cliff_online(method, steps, seed, epsilon=.1, alpha=.5):
    """悬崖行走，固定 ε。method="mc"：回合结束后才更新；"sarsa"：每一步都更新。

    返回 (各回合结束时的累计步数, 每次更新发生时的累计步数与累计更新次数)。
    """
    rng = np.random.default_rng(seed)
    q, counts = np.zeros((cliff.ROWS * cliff.COLS, 4)), np.zeros((cliff.ROWS * cliff.COLS, 4), dtype=np.int64)
    ends, update_steps, update_counts, t, n_updates = [], [0], [0], 0, 0
    while t < steps:
        state = cliff.to_index(cliff.START)
        action, trajectory = cliff.eps_greedy(q[state], epsilon, rng), []
        while t < steps:
            next_state, reward, done = cliff.step(state, action)
            t += 1
            next_action = cliff.eps_greedy(q[next_state], epsilon, rng)
            if method == "sarsa":
                sarsa_update(q, state, action, reward, next_state, next_action, done, alpha, gamma=1.)
                n_updates += 1
            else:
                trajectory.append((state, action, reward))
            state, action = next_state, next_action
            if done:
                if method == "mc":
                    n_updates += len(first_visit_update(q, counts, trajectory, gamma=1.))
                    update_steps.append(t)
                    update_counts.append(n_updates)
                ends.append(t)
                break
    if method == "sarsa":
        update_steps, update_counts = [0, t], [0, n_updates]
    return np.array(ends), np.array(update_steps), np.array(update_counts)


# ---------------------------------------------------------------- SARSA：学到的是带探索的策略（悬崖行走）

EDGE_CELL, RIGHT = cliff.to_index((2, 5)), 1          # 紧贴悬崖上方、位于中间的格子；动作 1 = 向右
EDGE_TRUE_VALUE = -7.                                 # 不乱走时：再向右 6 步、向下 1 步到终点，共 7 步


def greedy_return(q, limit=100):
    """按 argmax Q 走一遍的回报；limit 步内没到终点（兜圈子或反复掉崖）记 −limit。"""
    state, total = cliff.to_index(cliff.START), 0.
    for _ in range(limit):
        state, reward, done = cliff.step(state, int(q[state].argmax()))
        total += reward
        if done:
            return total
    return -float(limit)


def cliff_control(method, episodes, seed, epsilon=.1, alpha=.5, every=10):
    """与实验 2 相同的训练循环（固定 ε），每 every 回合记录：贪心策略的回报、Q(悬崖边, 向右)。"""
    rng = np.random.default_rng(seed)
    q, rows = np.zeros((cliff.ROWS * cliff.COLS, 4)), []
    for episode in range(episodes):
        state = cliff.to_index(cliff.START)
        action = cliff.eps_greedy(q[state], epsilon, rng)
        for _ in range(10000):
            next_state, reward, done = cliff.step(state, action)
            next_action = cliff.eps_greedy(q[next_state], epsilon, rng)
            if method == "sarsa":
                sarsa_update(q, state, action, reward, next_state, next_action, done, alpha, gamma=1.)
            else:
                q_learning_update(q, state, action, reward, next_state, done, alpha, gamma=1.)
            state, action = next_state, next_action
            if done:
                break
        if (episode + 1) % every == 0:
            rows.append((episode + 1, greedy_return(q), q[EDGE_CELL, RIGHT]))
    return np.array(rows)


# ---------------------------------------------------------------- Q-learning：表格不泛化（CartPole 离散化）

CARTPOLE_LOW, CARTPOLE_HIGH = np.array([-2.4, -3., -.21, -3.]), np.array([2.4, 3., .21, 3.])


def tabular_q_cartpole(seed, bins, steps, alpha=.1, gamma=.99, epsilon_end=.05, record_every=1000):
    """把 CartPole 的 4 个连续量各切成 bins 格（超出范围的归到边上的格子），做表格 Q-learning。

    ε 的日程与 DQN 相同（前一半步数从 1 线性降到 0.05）。返回 (回合记录, 已访问表项的比例随步数的变化, 表项总数)。
    """
    rng, env = np.random.default_rng(seed), CartPole(seed)
    q, visited, coverage = np.zeros((bins,) * 4 + (2,)), set(), []

    def cell(obs):
        return tuple(np.clip(((obs - CARTPOLE_LOW) / (CARTPOLE_HIGH - CARTPOLE_LOW) * bins).astype(int), 0, bins - 1))

    state, episodes, episode_return = cell(env.reset()), [], 0.
    for step in range(1, steps + 1):
        epsilon = 1. + min(1., (step - 1) / max(1, steps * .5)) * (epsilon_end - 1.)
        row = q[state]
        action = int(rng.integers(2)) if rng.random() < epsilon or row[0] == row[1] else int(row.argmax())
        obs, reward, terminated, truncated = env.step(action)
        next_state = cell(obs)
        visited.add(state + (action,))
        q[state + (action,)] += alpha * (reward + gamma * (not terminated) * q[next_state].max() - q[state + (action,)])
        episode_return += reward
        state = next_state
        if terminated or truncated:
            episodes.append((step, episode_return))
            state, episode_return = cell(env.reset()), 0.
        if step % record_every == 0:
            coverage.append((step, len(visited) / q.size))
    return np.array(episodes).reshape(-1, 2), np.array(coverage).reshape(-1, 2), q.size


# ---------------------------------------------------------------- 汇总用的小工具

def on_grid(steps, values, grid):
    """把"在 steps[i] 时刻记录的 values[i]"变成固定网格上的"最近一次记录"，便于跨运行取中位数。"""
    steps, values = np.asarray(steps), np.asarray(values, dtype=float)
    index = np.searchsorted(steps, grid, side="right") - 1
    return np.where(index >= 0, values[np.clip(index, 0, None)], np.nan)


def quantile(runs, q):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # 开头几个网格点可能还没有任何回合结束
        return np.nanquantile(np.asarray(runs, dtype=float), q, axis=0)


def fmt(values, digits=0):
    return "[" + ", ".join(f"{v:.{digits}f}" for v in values) + "]"


def return_curves(runs, grid):
    return np.array([curve_on_grid(np.asarray(run["episodes"], dtype=float).reshape(-1, 2), grid) for run in runs])


def timed(label, function):
    started = time.perf_counter()
    result = function()
    print(f"  {label:<44s} {time.perf_counter() - started:5.1f}s", flush=True)
    return result


# ---------------------------------------------------------------- 三组实验：只算数据

def collect_tabular(b):
    data = {}
    dp = dp_with_wrong_model()
    dp["mc"] = timed("DP 之后：MC 控制（真实打滑环境）",
                     lambda: [mc_control_on_real_env(seed, b.episodes, dp["real_model"]) for seed in range(b.mc_seeds)])
    data["dp"] = dp
    grid = np.linspace(0, b.cliff_steps, 201).astype(int)
    data["mc"] = {"grid": grid}
    for method in ("mc", "sarsa"):
        runs = timed(f"悬崖行走，{method.upper()}，{b.cliff_runs} 次运行",
                     lambda: [cliff_online(method, b.cliff_steps, seed) for seed in range(b.cliff_runs)])
        data["mc"][method] = {
            "completed": np.array([np.searchsorted(ends, grid, side="right") for ends, _, _ in runs]),
            "updates": np.array([np.interp(grid, s, c) if method == "sarsa" else on_grid(s, c, grid) for _, s, c in runs]),
            "first": [int(ends[0]) if len(ends) else None for ends, _, _ in runs]}
    lake = FrozenLake()
    exact = evaluate_policy(lake.model(), np.full((16, 4), .25), .99)
    td = {"initial_rmse": float(np.sqrt(np.mean(exact ** 2)))}
    for algorithm in ("td", "sarsa"):
        runs = timed(f"FrozenLake，{algorithm.upper()}，{b.td_seeds} 个种子",
                     lambda: [run_tabular(algorithm, seed, b.episodes) for seed in range(b.td_seeds)])
        td[algorithm] = np.array([[ret for _, ret in run["episodes"]] for run in runs])
        if algorithm == "td":
            td["rmse"] = np.array([[row["value_rmse"] for row in run["updates"]] for run in runs])
    data["td"] = td
    return data


def collect_control(b):
    data = {"sarsa": {}}
    for method in ("sarsa", "q-learning"):
        data["sarsa"][method] = np.array(timed(
            f"悬崖行走，{method}，贪心策略评估，{b.greedy_runs} 次运行",
            lambda: [cliff_control(method, b.cliff_episodes, seed) for seed in range(b.greedy_runs)]))
    data["grid"] = grid = np.linspace(0, b.steps, 31)[1:]
    table = {}
    for bins in b.bins:
        runs = timed(f"CartPole 表格 Q-learning，每维 {bins} 格",
                     lambda: [tabular_q_cartpole(seed, bins, b.steps) for seed in b.seeds])
        table[bins] = {"returns": np.array([curve_on_grid(episodes, grid) for episodes, _, _ in runs]),
                       "coverage_steps": runs[0][1][:, 0],
                       "coverage": np.array([coverage[:, 1] for _, coverage, _ in runs]), "size": runs[0][2]}
    data["table"] = table
    data["dqn"] = {}
    for name, kwargs in (("full", {}), ("no_target", {"target_interval": 1})):
        runs = timed(f"DQN，{'完整' if name == 'full' else '去掉目标网络'}",
                     lambda: [run_dqn(seed, b.steps, **kwargs) for seed in b.seeds])
        thin = slice(None, None, max(1, len(runs[0]["updates"]) // 400))
        data["dqn"][name] = {"returns": return_curves(runs, grid),
                             "q_steps": np.array([row["step"] for row in runs[0]["updates"]])[thin],
                             "q": np.array([[row["estimate"] for row in run["updates"]] for run in runs])[:, thin]}
    return data


def collect_policy(b):
    data = {"grid": np.linspace(0, b.steps, 31)[1:], "reinforce": {}, "ac": {}}
    grid = data["grid"]
    for name, baseline in (("none", False), ("baseline", True)):
        runs = timed(f"REINFORCE，每回合更新一次，{'减去' if baseline else '不减'} baseline",
                     lambda: [run_reinforce(seed, b.steps, batch_episodes=1, baseline=baseline) for seed in b.pg_seeds])
        data["reinforce"][name] = {
            "returns": return_curves(runs, grid),
            "entropy": np.array([on_grid([row["step"] for row in run["updates"]],
                                         [row["entropy"] for row in run["updates"]], grid) for run in runs])}
    variants = {
        "a2c": ("每批数据只做 1 次梯度更新（A2C），步长 3e-4", "A2C，步长 3e-4",
                Settings(algo="ppo", steps=b.steps, batch_size=1024, update_epochs=1, clip_ratio=NO_CLIP)),
        "a2c_lr": ("A2C，步长调大到 1e-2", "A2C，步长 1e-2",
                   Settings(algo="ppo", steps=b.steps, batch_size=1024, update_epochs=1, clip_ratio=NO_CLIP, lr=1e-2)),
        "reuse": ("同一批数据重复用 10 轮，不加限制，步长 3e-4", "重复 10 轮，不加限制",
                  Settings(algo="ppo", steps=b.steps, clip_ratio=NO_CLIP)),
        "ppo": ("PPO：重复用 10 轮 + clip，步长 3e-4", "PPO，步长 3e-4", Settings(algo="ppo", steps=b.steps)),
        "ppo_lr10": ("PPO，步长 3e-3", "PPO，步长 3e-3", Settings(algo="ppo", steps=b.steps, lr=3e-3)),
        "ppo_lr100": ("PPO，步长 3e-2", "PPO，步长 3e-2", Settings(algo="ppo", steps=b.steps, lr=3e-2)),
        "trpo": ("TRPO：没有策略步长，硬约束 KL ≤ 0.01", "TRPO", Settings(algo="trpo", steps=b.steps)),
    }
    for key, (label, short, settings) in variants.items():
        runs = timed(label, lambda: [run_actor_critic(settings, seed) for seed in b.seeds])
        data["ac"][key] = {"label": label, "short": short, "returns": return_curves(runs, grid),
                           "kl_steps": np.array([row["step"] for row in runs[0]["updates"]]),
                           "kl": np.array([[row["kl"] for row in run["updates"]] for run in runs]),
                           "eval": [run["eval"] for run in runs]}
    return data


# ---------------------------------------------------------------- 作图

def setup(pyplot):
    from matplotlib import font_manager
    installed = {font.name for font in font_manager.fontManager.ttflist}
    found = [name for name in CJK_FONTS if name in installed]
    if found:
        pyplot.rcParams["font.sans-serif"] = found + list(pyplot.rcParams["font.sans-serif"])
    else:
        print("提示：没有找到中文字体，图里的中文会显示成方框（Linux 上可安装 fonts-noto-cjk 后重跑）。")
    pyplot.rcParams["axes.unicode_minus"] = False


def band(ax, x, runs, color, label=None, style="-", low=0., high=1.):
    """中位数曲线 + [low, high] 分位数色带（默认最小–最大）。"""
    ax.plot(x, quantile(runs, .5), color=color, linestyle=style, linewidth=2, label=label)
    ax.fill_between(x, quantile(runs, low), quantile(runs, high), color=color, alpha=.13, linewidth=0)


def finish(ax, title, xlabel, ylabel, legend="best", **kwargs):
    ax.set_title(title, fontsize=11, loc="left")
    ax.set(xlabel=xlabel, ylabel=ylabel, **kwargs)
    ax.grid(alpha=.25, linewidth=.6)
    ax.spines[["top", "right"]].set_visible(False)
    if legend:
        ax.legend(fontsize=8.5, frameon=False, **(legend if isinstance(legend, dict) else {"loc": legend}))


def new_figure(pyplot, title):
    fig, axes = pyplot.subplots(2, 3, figsize=(19, 9.8), constrained_layout=True)
    fig.suptitle(title + "\n上排：失败的样子　下排：从内部看原因　（线 = 各次运行的中位数，色带 = 最小–最大）", fontsize=13)
    return fig, axes


def plot_tabular(pyplot, data, b):
    fig, axes = new_figure(pyplot, "每个算法卡在哪（一）：DP、MC、TD(0)")
    dp = data["dp"]
    sweeps = [row["sweep"] for row in dp["rows"]]
    mc_final = float(np.median([curve[-1, 1] for curve in dp["mc"]]))
    ax = axes[0, 0]
    ax.plot(sweeps, [row["believed"] for row in dp["rows"]], color=YELLOW, linewidth=2, marker="o", markersize=5,
            label="DP 按手里的模型（不打滑）算出的成功率")
    ax.plot(sweeps, [row["real"] for row in dp["rows"]], color=RED, linewidth=2, marker="o", markersize=5,
            label="同一个策略在真实环境（打滑）里的成功率")
    ax.axhline(dp["optimal"], color=GRAY, linestyle=":", linewidth=1.2, label=f"真实环境里的最优：{dp['optimal']:.2f}")
    finish(ax, "DP：模型错了，算得再准也没用", "DP 扫描次数", "100 步内走到终点的概率", legend="center left",
           ylim=(-.03, 1.05))
    ax = axes[1, 0]
    band(ax, dp["mc"][0][:, 0], [curve[:, 1] for curve in dp["mc"]], BLUE, "MC 控制：只用真实环境里采到的回合")
    ax.axhline(dp["rows"][-1]["real"], color=RED, linestyle="--", linewidth=1.5,
               label=f"DP（错的模型）：{dp['rows'][-1]['real']:.3f}")
    ax.axhline(dp["optimal"], color=GRAY, linestyle=":", linewidth=1.2, label=f"最优：{dp['optimal']:.2f}")
    finish(ax, "改法：不要模型，从真实交互里学（MC）", "训练回合数", "贪心策略的真实成功率", legend="upper left",
           ylim=(-.03, 1.05))

    mc = data["mc"]
    ax = axes[0, 1]
    band(ax, mc["grid"], mc["sarsa"]["completed"], BLUE, "TD 控制（SARSA）：每一步都更新")
    band(ax, mc["grid"], mc["mc"]["completed"], RED, "MC 控制：回合结束才更新")
    ax.annotate(f"MC：{b.cliff_steps} 步只完成 {np.median(mc['mc']['completed'][:, -1]):.0f} 个回合", color=RED, fontsize=9,
                xy=(mc["grid"][-1] * .62, np.median(mc["mc"]["completed"][:, -1])), xytext=(0, 14),
                textcoords="offset points")
    finish(ax, "MC：回合不结束，就一次也学不了", "环境步数", "已完成的回合数（累计）", legend="upper left")
    ax = axes[1, 1]
    band(ax, mc["grid"], np.maximum(mc["sarsa"]["updates"], .5), BLUE, "SARSA")
    band(ax, mc["grid"], np.maximum(mc["mc"]["updates"], .5), RED, "MC")
    finish(ax, "原因：MC 在回合中途一次更新也没有（贴底 = 0 次）", "环境步数", "Q 表被更新的次数（累计，对数坐标）",
           legend={"loc": "center", "bbox_to_anchor": (.62, .66)}, yscale="log")

    td = data["td"]
    window = max(1, b.episodes // 50)
    kernel = np.ones(window) / window
    episodes = np.arange(window, td["td"].shape[1] + 1)
    ax = axes[0, 2]
    for key, color, label in (("sarsa", BLUE, "SARSA：边评估边改进（训练中的成功率）"),
                              ("td", RED, "TD(0)：被它评估的随机策略的成功率")):
        band(ax, episodes, [np.convolve(run, kernel, mode="valid") for run in td[key]], color, label)
    finish(ax, "TD(0)：只评估，不改进", "训练回合数", f"成功率（最近 {window} 回合平均）", legend="center left",
           ylim=(-.03, 1.05))
    ax = axes[1, 2]
    every = max(1, b.episodes // 100)
    x = np.concatenate([[0], every * np.arange(1, td["rmse"].shape[1] + 1)])
    band(ax, x, np.column_stack([np.full(len(td["rmse"]), td["initial_rmse"]), td["rmse"]]), RED)
    finish(ax, "内部：TD(0) 确实把随机策略的 V 学准了", "训练回合数", "V 与真值的 RMSE", legend=None, ylim=(0, None))
    return save(fig, "failure_modes_tabular")


def plot_control(pyplot, data, b):
    fig, axes = new_figure(pyplot, "每个算法卡在哪（二）：SARSA、Q-learning、DQN")
    ax = axes[0, 0]
    for key, color, label in (("q-learning", BLUE, "Q-learning 学到的贪心策略"), ("sarsa", RED, "SARSA 学到的贪心策略")):
        runs = data["sarsa"][key]
        reached = np.where(runs[:, :, 1] > -100, runs[:, :, 1], np.nan)          # 走不到终点的评估不参与分位数
        band(ax, runs[0, :, 0], reached, color, label, low=.25, high=.75)
    ax.axhline(-13, color=GRAY, linestyle=":", linewidth=1.2, label="最短路：−13")
    finish(ax, "SARSA：探索不关，就到不了最优（色带 = 25%–75%）", "训练回合数", "贪心策略走到终点时的回报（越高越好）",
           legend="lower right", ylim=(-24, -11))
    ax = axes[1, 0]
    for key, color, label in (("q-learning", BLUE, "Q-learning"), ("sarsa", RED, "SARSA")):
        runs = data["sarsa"][key]
        ax.plot(runs[0, :, 0], runs[:, :, 2].mean(0), color=color, linewidth=2, label=label)
    ax.axhline(EDGE_TRUE_VALUE, color=GRAY, linestyle=":", linewidth=1.2, label="不乱走时的真实值：−7")
    finish(ax, "原因：SARSA 把「自己会乱走掉崖」算进了价值", "训练回合数", "Q(悬崖边的格子, 向右)，各次运行平均",
           legend="center right")

    grid = data["grid"]
    styles = dict(zip(sorted(data["table"]), ((YELLOW, "-"), (GREEN, "-"), (RED, "-"), (GRAY, "--"))))
    ax = axes[0, 1]
    for bins, table in sorted(data["table"].items()):
        color, style = styles[bins]
        band(ax, grid, table["returns"], color, f"表格，每维 {bins} 格（{table['size']:,} 个表项）", style)
    band(ax, grid, data["dqn"]["full"]["returns"], BLUE, "神经网络拟合 Q（DQN）")
    finish(ax, "Q-learning：格子粗了分不清，细了学不过来", "环境步数", "训练回报（最近 20 回合平均）", legend="upper left",
           ylim=(0, None))
    ax = axes[1, 1]
    for bins, table in sorted(data["table"].items()):
        color, style = styles[bins]
        band(ax, table["coverage_steps"], table["coverage"], color, f"每维 {bins} 格", style)
    finish(ax, "原因：每个表项都要亲自访问才学得到", "环境步数", "访问过的表项占比（对数坐标）", legend="center right",
           yscale="log")

    dqn = data["dqn"]
    ax = axes[0, 2]
    band(ax, grid, dqn["full"]["returns"], BLUE, "完整 DQN（回放 + 目标网络）")
    band(ax, grid, dqn["no_target"]["returns"], RED, "去掉目标网络")
    finish(ax, "DQN：没有目标网络就发散；有了也不稳", "环境步数", "训练回报（最近 20 回合平均）", legend="upper left",
           ylim=(0, None))
    ax = axes[1, 2]
    band(ax, dqn["full"]["q_steps"], np.maximum(dqn["full"]["q"], 1e-2), BLUE, "完整 DQN")
    band(ax, dqn["no_target"]["q_steps"], np.maximum(dqn["no_target"]["q"], 1e-2), RED, "去掉目标网络")
    ax.axhline(100, color=GRAY, linestyle=":", linewidth=1.2, label="Q 的上限 1/(1−γ) = 100")
    finish(ax, "原因：目标跟着自己一起涨，Q 估计失控", "环境步数", "batch 内 Q(s,a) 的平均（对数坐标）", legend="lower right",
           yscale="log")
    return save(fig, "failure_modes_control")


def plot_policy(pyplot, data, b):
    fig, axes = new_figure(pyplot, "每个算法卡在哪（三）：REINFORCE、Actor-Critic、PPO")
    grid, pg, ac = data["grid"], data["reinforce"], data["ac"]
    ax = axes[0, 0]
    band(ax, grid, pg["baseline"]["returns"], BLUE, "减去 baseline（这一回合各步回报的平均）")
    band(ax, grid, pg["none"]["returns"], RED, "不减 baseline：权重就是回报 G")
    finish(ax, "REINFORCE：不减 baseline，策略塌成确定性的", "环境步数", "训练回报（最近 20 回合平均）", legend="upper left",
           ylim=(0, 520))
    ax = axes[1, 0]
    band(ax, grid, pg["baseline"]["entropy"], BLUE, "减去 baseline")
    band(ax, grid, pg["none"]["entropy"], RED, "不减 baseline")
    ax.axhline(np.log(2), color=GRAY, linestyle=":", linewidth=1.2, label="两个动作各 50%：ln 2 ≈ 0.69")
    finish(ax, "原因：熵掉到 0，只会选一个动作，采不到别的", "环境步数", "策略熵", legend="upper right", ylim=(-.02, .95),
           yticks=np.arange(0, .71, .1))

    panels = ((1, "Actor-Critic：数据只用一次学不动，随便重复用会崩",
               (("ppo", BLUE, "-"), ("a2c", RED, "-"), ("reuse", YELLOW, "-"), ("a2c_lr", GREEN, "--"))),
              (2, "PPO：clip 不是硬约束，步长过大照样崩，而且回不来",
               (("ppo", BLUE, "-"), ("ppo_lr10", GREEN, "-"), ("ppo_lr100", RED, "-"), ("trpo", YELLOW, "--"))))
    for column, title, series in panels:
        ax = axes[0, column]
        for key, color, style in series:
            band(ax, grid, ac[key]["returns"], color, ac[key]["label"], style)
        finish(ax, title, "环境步数", "训练回报（最近 20 回合平均）", legend="upper left", ylim=(0, 720),
               yticks=range(0, 501, 100))
        ax = axes[1, column]
        for key, color, style in series:
            band(ax, ac[key]["kl_steps"], np.maximum(ac[key]["kl"], 1e-9), color, ac[key]["short"], style)
        ax.axhline(.01, color=GRAY, linestyle=":", linewidth=1.2, label="0.01（TRPO 的 δ）")
        finish(ax, "原因：每次更新让策略移动了多远（贴底 = 策略不再变化）" if column == 2
               else "原因：每次更新让策略移动了多远", "环境步数", "更新前后策略的 KL（对数坐标）",
               legend="lower left" if column == 2 else "lower right", yscale="log", ylim=(5e-10, 50))
    return save(fig, "failure_modes_policy")


# ---------------------------------------------------------------- 文字汇总（README 里的数字都来自这里）

def report_tabular(data, b):
    dp, mc, td = data["dp"], data["mc"], data["td"]
    last = dp["rows"][-1]
    finals = [curve[-1, 1] for curve in dp["mc"]]
    print(f"\nDP（错的模型）：{last['sweep']} 次扫描后残差 {last['residual']:.1e}；它算出的成功率 {last['believed']:.3f}，"
          f"真实成功率 {last['real']:.3f}；真实最优 {dp['optimal']:.3f}")
    print("  各次扫描后的真实成功率：" + fmt([row["real"] for row in dp["rows"]], 3))
    print(f"  MC 控制（{b.episodes} 回合，{len(finals)} 个种子）贪心策略的真实成功率：{fmt(sorted(finals), 2)}，"
          f"中位 {np.median(finals):.2f}")
    for method in ("sarsa", "mc"):
        done, first = mc[method]["completed"][:, -1], [f for f in mc[method]["first"] if f is not None]
        print(f"悬崖行走 {method.upper():5s}：{b.cliff_steps} 步内完成的回合数 中位 {np.median(done):.0f}"
              f"（最少 {done.min()}，最多 {done.max()}）；第 1 个回合的长度中位 {np.median(first) if first else np.nan:.0f} 步；"
              f"Q 表更新次数中位 {np.median(mc[method]['updates'][:, -1]):.0f}")
    tail = max(1, b.episodes // 10)
    print(f"FrozenLake 最后 {tail} 回合的成功率：TD(0) 评估的随机策略 {td['td'][:, -tail:].mean():.3f}，"
          f"SARSA {td['sarsa'][:, -tail:].mean():.3f}；TD(0) 的 V RMSE：{td['initial_rmse']:.3f} → "
          f"{np.median(td['rmse'][:, -1]):.3f}（最后 10 次记录的中位 {np.median(td['rmse'][:, -10:]):.3f}）")


def report_control(data, b):
    for key in ("sarsa", "q-learning"):
        runs = data["sarsa"][key]
        tail = runs[:, -10:, 1]
        print(f"悬崖行走 {key:10s}：最后 100 回合里贪心策略的回报 中位 {np.median(tail):.0f}，"
              f"走不到终点的比例 {np.mean(tail <= -100):.0%}；Q(悬崖边, 向右) 平均 {runs[:, -10:, 2].mean():.1f}")
    for bins, table in sorted(data["table"].items()):
        print(f"CartPole 表格 每维 {bins:2d} 格（{table['size']:7,d} 个表项）：最后的训练回报 {fmt(table['returns'][:, -1])}，"
              f"访问过 {table['coverage'][:, -1].mean():.1%} 的表项")
    for name, label in (("full", "完整 DQN"), ("no_target", "去掉目标网络")):
        dqn = data["dqn"][name]
        print(f"{label}：最后的训练回报 {fmt(dqn['returns'][:, -1])}，训练中的最高 {fmt(np.nanmax(dqn['returns'], 1))}；"
              f"Q 估计最后 {fmt(dqn['q'][:, -1], 1)}，最大 {fmt(dqn['q'].max(1), 1)}")


def report_policy(data, b):
    for name, label in (("none", "REINFORCE 不减 baseline"), ("baseline", "REINFORCE 减 baseline")):
        pg = data["reinforce"][name]
        print(f"{label}：最后的训练回报 {fmt(pg['returns'][:, -1])}，训练中的最高 {fmt(np.nanmax(pg['returns'], 1))}，"
              f"最后的熵 {fmt(pg['entropy'][:, -1], 3)}")
    for key, run in data["ac"].items():
        kl = run["kl"]
        print(f"{run['label']}：最后 {fmt(run['returns'][:, -1])}，最高 {fmt(np.nanmax(run['returns'], 1))}，"
              f"贪心评估 {fmt(run['eval'])}；每次更新的 KL 中位 {np.median(kl):.2g}、最大 {kl.max():.2g}，"
              f"超过 0.01 的更新占 {np.mean(kl > .01):.0%}")


PARTS = {"tabular": (collect_tabular, plot_tabular, report_tabular),
         "control": (collect_control, plot_control, report_control),
         "policy": (collect_policy, plot_policy, report_policy)}


def budget(seeds=(0, 1, 2), steps=60000, episodes=15000, cliff_steps=20000, cliff_runs=20, cliff_episodes=500,
           greedy_runs=30, mc_seeds=5, td_seeds=3, pg_seeds=(0, 1, 2, 3, 4), bins=(3, 6, 24)):
    return SimpleNamespace(**locals())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=tuple(PARTS), nargs="+", default=list(PARTS), help="只生成其中几张图")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="CartPole 实验的种子（默认 0 1 2；REINFORCE 跑得快，默认用 0–4）")
    parser.add_argument("--steps", type=int, default=60000, help="CartPole 实验的环境步数")
    args = parser.parse_args()
    b = budget(steps=args.steps) if args.seeds is None else budget(tuple(args.seeds), args.steps, pg_seeds=tuple(args.seeds))
    pyplot = plt()
    setup(pyplot)
    for part in args.only:
        collect, plot, report = PARTS[part]
        print(f"\n== {part}")
        data = collect(b)
        report(data, b)
        plot(pyplot, data, b)


if __name__ == "__main__":
    main()
