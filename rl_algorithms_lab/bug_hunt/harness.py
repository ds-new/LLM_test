"""Bug Hunt 的公共部分：正常版本的参考数据、症状图、修复检查。

这里只有"正常版本跑出来的数字"（reference.json），没有任何 case 的答案。
"""
import importlib
import json
import warnings
from pathlib import Path

import numpy as np

from ..experiments.trpo_vs_ppo import CartPole, categorical_kl, log_softmax

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference.json"
SYMPTOMS = HERE / "symptoms"                                 # 随工程提供的症状图（看指标）
INSIDE = HERE / "inside"                                     # 随工程提供的内部视图（看算法内部）
OUTPUT = HERE.parent / "runs" / "bug_hunt"                   # symptoms / inspect 命令重新生成的图
SNAPSHOTS = (3, 30, 90)                                      # inspect 默认查看的第几次更新
INSPECT_SEED = 1             # 正常版本里种子 1 学得最慢，整个训练过程中都有以终止结束的回合，内部视图信息最全
CASES = {1: "PPO（CartPole）", 2: "PPO（CartPole）", 3: "PPO（CartPole）"}
SEEDS = (0, 1, 2)
TOTAL_STEPS = 100_000
CHECK_KEYS = ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac", "grad_norm", "kl",
              "value_mean", "target_mean", "adv_std")

# (列名, 标题, 纵轴刻度, 对数坐标的显示下限)
PANELS = (
    ("return", "训练回报（最近 20 回合平均）", "linear", None),
    ("policy_loss", "policy_loss", "linear", None),
    ("value_loss", "value_loss = mean((V − R)²)", "log", 1e-7),
    ("entropy", "策略熵", "linear", None),
    ("approx_kl", "approx_kl（更新过程中，k3）", "symlog", None),
    ("kl", "KL(π_old‖π_new)（整批更新后，精确）", "log", 1e-6),
    ("clip_frac", "clip_frac", "linear", None),
    ("grad_norm", "梯度范数（裁剪前）", "log", 1e-2),
    ("value_mean", "V(s) 的平均值", "linear", None),
    ("target_mean", "价值目标 R 的平均值", "linear", None),
    ("adv_std", "优势 A 的标准差（标准化前）", "log", 1e-4),
)


def load_case(n):
    if n not in CASES:
        raise SystemExit(f"没有 case {n}；现有：{', '.join(map(str, CASES))}")
    return importlib.import_module(f"{__package__}.case{n}")


def load_reference():
    return json.loads(REFERENCE.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 修复检查

class _ShortCartPole(CartPole):
    max_steps = 20          # 时间上限改短，让"终止"和"截断"在一小批数据里都会出现


def fingerprint(module):
    """在固定种子的小环境上连续跑 2 次 train_step，记录统计量、结束的回合和参数的随机投影。"""
    env = _ShortCartPole(7)
    agent = module.make_agent(123)
    obs, episode_return = env.reset(), 0.
    stats_list, finished_list = [], []
    for _ in range(2):
        stats, obs, episode_return, finished = module.train_step(env, agent, obs, episode_return)
        stats_list.append({key: float(stats[key]) for key in CHECK_KEYS})
        finished_list.append([[int(t), float(r)] for t, r in finished])
    rng = np.random.default_rng(2024)
    actor, critic = agent[1], agent[2]
    return {"stats": stats_list, "finished": finished_list,
            "actor": (rng.normal(size=(16, actor.theta.size)) @ actor.theta).tolist(),
            "critic": (rng.normal(size=(16, critic.theta.size)) @ critic.theta).tolist()}


def _same(actual, expected):
    if isinstance(expected, dict):
        return isinstance(actual, dict) and actual.keys() == expected.keys() and all(
            _same(actual[k], expected[k]) for k in expected)
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(
            _same(a, e) for a, e in zip(actual, expected))
    return bool(np.isclose(actual, expected, rtol=1e-6, atol=1e-9))


def check(n):
    """修好了返回 True。只给结论，不说哪里不对。"""
    module = load_case(n)
    try:
        ok = _same(fingerprint(module), load_reference()["check"])
    except Exception as error:                       # 改代码时写错导致运行出错
        print(f"✗ case {n} 运行出错：{type(error).__name__}: {error}")
        return False
    if ok:
        print(f"✓ case {n} 修好了：与正常版本逐项一致。\n  "
              f"可以运行 python -m rl_algorithms_lab.bug_hunt symptoms {n} 看看修好后的曲线。")
    else:
        print(f"✗ case {n} 还没修好。（如果你为了做实验改过超参数或随机数的用法，先改回来再检查。）")
    return ok


# ---------------------------------------------------------------- 症状图

def _rolling_on_grid(episodes, grid, window=20):
    """每个网格点上，取此前结束的最近 window 个回合的平均回报。"""
    episodes = np.asarray(episodes, dtype=float).reshape(-1, 2)
    out = np.full(len(grid), np.nan)
    for i, step in enumerate(grid):
        done = episodes[episodes[:, 0] <= step, 1]
        if len(done):
            out[i] = done[-window:].mean()
    return out


def _curves(runs, key):
    """返回 (x, [种子数, 点数])。"""
    if key == "return":
        grid = np.linspace(0, TOTAL_STEPS, 101)
        return grid, np.array([_rolling_on_grid(run["episodes"], grid) for run in runs])
    steps = np.array([u["step"] for u in runs[0]["updates"]])
    return steps, np.array([[u[key] for u in run["updates"]] for run in runs])


def run_case(n, seeds=SEEDS, total_steps=TOTAL_STEPS):
    module = load_case(n)
    runs = []
    for seed in seeds:
        print(f"  case {n}：种子 {seed} 训练中（{total_steps} 步）…", flush=True)
        runs.append(module.train(seed, total_steps))
    return runs


def plot_symptoms(n, runs, output, reference=None):
    from ..visualize import _matplotlib
    plt = _matplotlib()
    healthy = (reference or load_reference())["healthy"]
    fig, axes = plt.subplots(3, 4, figsize=(19, 12), constrained_layout=True)
    for ax, (key, title, scale, floor) in zip(axes.flat, PANELS):
        for label, group, color in (("正常版本", healthy, "0.55"), (f"case {n}", runs, "tab:red")):
            x, y = _curves(group, key)
            with warnings.catch_warnings():              # 训练刚开始还没有结束的回合时，回报曲线是 NaN
                warnings.simplefilter("ignore", RuntimeWarning)
                median, low, high = np.nanmedian(y, 0), np.nanmin(y, 0), np.nanmax(y, 0)
            ax.plot(x, median, color=color, linewidth=1.8, label=label)
            ax.fill_between(x, low, high, color=color, alpha=.18, linewidth=0)
        if scale == "symlog":
            ax.set_yscale("symlog", linthresh=1e-4)
        elif scale == "log":
            ax.set_yscale("log")
            ax.set_ylim(bottom=max(ax.get_ylim()[0], floor))
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("环境步数", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=.25)
    legend = axes.flat[-1]
    legend.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    legend.legend(handles, labels, loc="upper left", fontsize=12, frameon=False)
    legend.text(0, .55, f"实线：{len(SEEDS)} 个种子的中位数\n阴影：种子间的最小值–最大值\n"
                        f"除第一张外，每个点对应一次策略更新\n（每批 1024 步）", fontsize=11, va="top")
    fig.suptitle(f"Bug Hunt · Case {n}：{CASES[n]} —— 先只看这些曲线，写下你的诊断", fontsize=15)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=110)
    plt.close(fig)
    return output


def symptoms(n):
    runs = run_case(n)
    path = plot_symptoms(n, runs, OUTPUT / f"case{n}.png")
    print(f"症状图已保存：{path}\n（随工程提供的原始症状图在 {SYMPTOMS / f'case{n}.png'}，可以对照）")
    return path


# ---------------------------------------------------------------- 看算法内部

def true_returns(batch, gamma):
    """只用这批数据里真实拿到的奖励计算折扣回报 G_t，完全不依赖 critic。

    只有所在回合在本批内以"终止"结束的步，G 才是确定的；被时间上限截断、或被批次边界切开的回合，
    之后本来还会有奖励，记为 NaN。同时返回距离终止还有几步（终止那一步记为 1）。
    """
    n = len(batch["rewards"])
    G, to_end = np.full(n, np.nan), np.full(n, np.nan)
    g, d, known = 0., 0, False
    for t in reversed(range(n)):
        if batch["terminated"][t]:
            g, d, known = 0., 0, True
        elif batch["truncated"][t]:
            known = False
        if known:
            g = batch["rewards"][t] + gamma * g
            d += 1
            G[t], to_end[t] = g, d
    return G, to_end


def _inside_record(module, actor, before, thetas, batch, adv_raw):
    """一次更新的内部数据。旧策略 π_old 直接用更新前的参数重新计算（就是采样时的策略），不依赖 batch 里存的值。"""
    obs, actions = batch["obs"], batch["actions"]
    rows = np.arange(len(actions))
    lsm_old = log_softmax(actor.forward(obs, before)[0])
    epochs = getattr(module, "EPOCHS", 10)
    per_epoch = max(1, len(thetas) // epochs)
    kl_epochs = [float(categorical_kl(lsm_old, log_softmax(actor.forward(obs, thetas[min(e * per_epoch, len(thetas)) - 1])[0])).mean())
                 for e in range(1, epochs + 1)] if thetas else []
    lsm_new = log_softmax(actor.forward(obs)[0])
    G, to_end = true_returns(batch, getattr(module, "GAMMA", .99))
    return {"ratio": np.exp(lsm_new[rows, actions] - lsm_old[rows, actions]), "adv": np.asarray(batch["adv"], float),
            "adv_raw": adv_raw, "kl_epochs": kl_epochs, "values": np.asarray(batch["values"], float),
            "targets": np.asarray(batch["targets"], float), "G": G, "to_end": to_end,
            "clip": getattr(module, "CLIP", .2), "steps": len(actions)}


def inspect(case, seed=INSPECT_SEED, at=SNAPSHOTS):
    """训练到 max(at) 次更新为止；在第 at 次更新时把算法内部的量取出来。

    做法是从外面"包住"case 里的 compute_gae 和 ppo_update（不改 case 文件），记录传给更新的那批数据、
    每个 minibatch 之后的策略参数，再由这里独立计算真实的概率比、KL 与折扣回报。case 可以是编号或模块。
    """
    module = load_case(case) if isinstance(case, int) else case
    records, counter, last = {}, [0], {}
    original_gae, original_update = module.compute_gae, module.ppo_update

    def compute_gae(batch, *args, **kwargs):
        adv = original_gae(batch, *args, **kwargs)
        last["adv_raw"] = np.array(adv, dtype=float, copy=True)
        return adv

    def ppo_update(actor, critic, opt_actor, opt_critic, batch, rng):
        counter[0] += 1
        if counter[0] not in at:
            return original_update(actor, critic, opt_actor, opt_critic, batch, rng)
        before, thetas, original_step = actor.theta.copy(), [], opt_actor.step

        def step(params, grad):
            original_step(params, grad)
            thetas.append(params.copy())

        opt_actor.step = step
        try:
            stats = original_update(actor, critic, opt_actor, opt_critic, batch, rng)
        finally:
            del opt_actor.step
        records[counter[0]] = _inside_record(module, actor, before, thetas, batch, last.get("adv_raw"))
        return stats

    module.compute_gae, module.ppo_update = compute_gae, ppo_update
    try:
        module.train(seed, max(at) * getattr(module, "ROLLOUT_STEPS", 1024))
    finally:
        module.compute_gae, module.ppo_update = original_gae, original_update
    return records


def _last_terminated_episode(record):
    """本批中最后一个以终止结束的回合的下标（按时间顺序）。没有则返回空数组。"""
    to_end = record["to_end"]
    ends = np.flatnonzero(to_end == 1)
    if not len(ends):
        return np.array([], dtype=int)
    end = ends[-1]
    start = end
    while start > 0 and to_end[start - 1] == to_end[start] + 1:
        start -= 1
    return np.arange(start, end + 1)


def plot_inside(title, records, output):
    from ..visualize import _matplotlib
    plt = _matplotlib()
    snapshots = sorted(records)
    fig, axes = plt.subplots(len(snapshots), 6, figsize=(28, 4.6 * len(snapshots)), constrained_layout=True,
                             squeeze=False)
    for row, k in zip(axes, snapshots):
        r = records[k]
        eps, ratio, adv = r["clip"], np.clip(r["ratio"], 1e-2, 1e2), r["adv"]
        known = ~np.isnan(r["G"])
        # ① 概率比的分布
        ax = row[0]
        ax.hist(ratio, bins=np.logspace(-2, 2, 81), color="tab:purple", alpha=.8)
        ax.set_xscale("log")
        for x in (1 - eps, 1 + eps):
            ax.axvline(x, color="k", linestyle="--", linewidth=.8)
        outside = float(((r["ratio"] < 1 - eps) | (r["ratio"] > 1 + eps)).mean())
        ax.set_title(f"第 {k} 次更新\n① ρ = π_new/π_old 的分布（整批更新后）\n超出 [{1 - eps:.1f}, {1 + eps:.1f}] 的样本：{outside:.0%}",
                     fontsize=10)
        ax.set_xlabel("ρ（对数坐标）", fontsize=9)
        # ② 优势与概率比
        ax = row[1]
        ax.axhspan(1 + eps, 1e2, xmin=.5, xmax=1, color="tab:red", alpha=.08)
        ax.axhspan(1e-2, 1 - eps, xmin=0, xmax=.5, color="tab:red", alpha=.08)
        ax.scatter(adv, ratio, s=4, alpha=.4, color="tab:purple", linewidths=0)
        lim = max(3., float(np.abs(adv).max()) * 1.05) if len(adv) else 3.
        ax.set_xlim(-lim, lim)
        ax.set_yscale("log")
        ax.set_ylim(1e-2, 1e2)
        ax.axvline(0, color="k", linewidth=.6)
        for y in (1 - eps, 1 + eps):
            ax.axhline(y, color="k", linestyle="--", linewidth=.8)
        ax.set_title("② 每个样本的 A 与 ρ\n浅红色：clip 应当让它停下来的区域", fontsize=10)
        ax.set_xlabel("标准化后的优势 A", fontsize=9)
        ax.set_ylabel("ρ", fontsize=9)
        # ③ 每一轮之后的 KL
        ax = row[2]
        if r["kl_epochs"]:
            ax.plot(range(1, len(r["kl_epochs"]) + 1), r["kl_epochs"], "o-", color="tab:purple")
            ax.set_yscale("log")
        ax.set_title("③ 每一轮（epoch）结束后的 KL(π_old‖π)", fontsize=10)
        ax.set_xlabel("轮次", fontsize=9)
        # ④ 估值、目标与真实回报
        ax = row[3]
        if known.any():
            ax.scatter(r["G"][known], r["values"][known], s=5, alpha=.4, label="critic 的估值 V(s)", color="tab:blue")
            ax.scatter(r["G"][known], r["targets"][known], s=5, alpha=.4, label="价值目标 R", color="tab:orange")
            top = float(np.nanmax(np.concatenate([r["G"][known], r["values"][known], r["targets"][known]])))
            low = float(np.nanmin(np.concatenate([r["G"][known], r["values"][known], r["targets"][known]])))
            ax.plot([min(low, 0), top], [min(low, 0), top], color="k", linewidth=.8, label="y = x")
            ax.legend(fontsize=8, markerscale=3)
        else:
            ax.text(.5, .5, "这批数据里没有以终止结束的回合\n（回合都撑到了时间上限或批次末尾）", ha="center", va="center",
                    transform=ax.transAxes, fontsize=9)
        ax.set_title("④ V(s) 与价值目标 R，对照真实折扣回报 G", fontsize=10)
        ax.set_xlabel("真实折扣回报 G（只用本批内以终止结束的回合）", fontsize=9)
        # ⑤ 一个回合里的变化
        ax = row[4]
        index = _last_terminated_episode(r)
        if len(index):
            t = np.arange(len(index))
            ax.plot(t, r["G"][index], color="k", linewidth=2, label="真实折扣回报 G")
            ax.plot(t, r["values"][index], color="tab:blue", label="V(s)")
            ax.plot(t, r["targets"][index], color="tab:orange", label="价值目标 R")
            ax.legend(fontsize=8)
            ax.set_xlabel(f"回合内的步数（共 {len(index)} 步，最后一步之后回合终止）", fontsize=9)
        else:
            ax.text(.5, .5, "没有以终止结束的回合", ha="center", va="center", transform=ax.transAxes, fontsize=9)
        ax.set_title("⑤ 本批最后一个以终止结束的回合", fontsize=10)
        # ⑥ 优势与距离终止的步数
        ax = row[5]
        if known.any():
            distance = r["to_end"][known].astype(int)
            horizon = min(60, int(distance.max()))
            xs = np.arange(1, horizon + 1)
            ys = [adv[known][distance == x].mean() if (distance == x).any() else np.nan for x in xs]
            ax.plot(xs, ys, "o-", markersize=3, color="tab:green")
            ax.axhline(0, color="k", linewidth=.6)
        else:
            ax.text(.5, .5, "没有以终止结束的回合", ha="center", va="center", transform=ax.transAxes, fontsize=9)
        ax.set_title("⑥ 平均优势 A 与距离终止的步数", fontsize=10)
        ax.set_xlabel("距离回合终止还有几步（1 = 终止前的最后一个动作）", fontsize=9)
        for ax in row:
            ax.tick_params(labelsize=8)
            ax.grid(alpha=.25)
    fig.suptitle(title, fontsize=15)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=100)
    plt.close(fig)
    return output


def inspect_case(n, seed=INSPECT_SEED, at=SNAPSHOTS):
    print(f"  case {n}：种子 {seed}，训练到第 {max(at)} 次更新，记录第 {', '.join(map(str, at))} 次更新的内部数据…", flush=True)
    records = inspect(n, seed, at)
    path = plot_inside(f"Bug Hunt · Case {n}：看算法内部（种子 {seed}）", records, OUTPUT / f"case{n}_inside.png")
    print(f"内部视图已保存：{path}\n（正常版本的内部视图在 {INSIDE / 'healthy.png'}，可以对照）")
    return path
