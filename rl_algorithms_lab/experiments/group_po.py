"""GRPO 及其四个后继（DAPO、GSPO、GiGPO、GIPO）：与前面算法的对比、GRPO 卡在哪、后继各自的坑。

    python -m rl_algorithms_lab.experiments.group_po                   # 三张图（2 个进程约 6 分钟，4 个进程约 3 分钟）
    python -m rl_algorithms_lab.experiments.group_po --only compare    # 只画对比图
    python -m rl_algorithms_lab.experiments.group_po --only defects    # 只画"GRPO 卡在哪"
    python -m rl_algorithms_lab.experiments.group_po --only pits       # 只画"后继各自的坑"
    python -m rl_algorithms_lab.experiments.group_po --workers 8       # 并行进程数（默认 min(4, CPU 核数)）
    python -m rl_algorithms_lab.experiments.group_po --wandb           # 每次运行结束后把逐步指标上传到 wandb

只依赖 numpy + matplotlib。五种算法各用最适合暴露其问题的小环境：

  玩具 LLM 任务（llm_rl/ 的 DigitSum，表格策略，从同一个"预训练"先验出发）
    GRPO   组内优势 + 逐 token 的 PPO 裁剪 + 对参考策略的 KL 惩罚
    DAPO   裁剪上界放宽（Clip-Higher）+ 动态采样（只留"有对有错"的组）+ token 级损失，不加 KL
    GSPO   整条回答一个重要性比值（逐 token 比值的几何平均），按回答裁剪
  多步智能体任务（不打滑的 FrozenLake，每条轨迹 = 一次交互，同一起点采 N 条轨迹为一组）
    GiGPO  回合级优势 + 步级优势：组内访问过同一状态的各步，比较它们之后的折扣回报
  数据陈旧的回放（CartPole，actor-critic，每轮只采 256 步，在最近 32 批数据上更新）
    GIPO   用高斯信任权重 exp(-(log ρ)²/2σ²) 代替 PPO 的硬裁剪

图：
  group_po_compare.png           DigitSum 上的统一对比：REINFORCE / RLOO / PPO / GRPO、GRPO 与四个后继、
                                 以及表格价值方法（MC / SARSA / Q-learning）和已知模型的 DP
  group_po_grpo_defects.png      GRPO 卡在哪，每个后继改了什么（上排现象，下排内部量）
  group_po_successor_pits.png    四个后继各自的坑（上排现象，下排内部量）

没有复现出来的现象也照实画出、照实说明：例如 GSPO 论文里 GRPO 逐 token 裁剪导致的训练崩溃，
在这个表格玩具里没有出现；GIPO 在这里前期更快、后期反而不如硬裁剪稳定。
"""
import argparse
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np

from ..algorithms.dp import value_iteration
from ..algorithms.mc import first_visit_update
from ..algorithms.q_learning import q_learning_update
from ..algorithms.sarsa import sarsa_update
from ..llm_rl.policy import Adam as TableAdam
from ..llm_rl.policy import TabularPolicy, log_softmax, softmax
from ..llm_rl.task import DigitSumTask
from ..llm_rl.train import make_config, train
from ._common import plt, save
from .failure_modes import BLUE, GRAY, GREEN, RED, YELLOW, band, finish, fmt, on_grid, quantile, setup
from .loss_anatomy import FrozenLake
from .trpo_vs_ppo import MLP, Adam, CartPole, categorical_kl, clip_by_global_norm, curve_on_grid, gae, greedy_eval

# ---------------------------------------------------------------- 玩具 LLM 任务（DigitSum）

# 标准任务：16 道题，回答最长 10 个 token；长回答任务：回答平均约 14 个 token（先验更晚输出 EOS）
STANDARD = {"task": {"max_len": 10, "targets": tuple(range(1, 17))}, "prior": {}}
LONG = {"task": {"max_len": 24, "targets": tuple(range(4, 34, 2))}, "prior": {"eos_start": -4., "eos_slope": .25}}
KEYS = ("exact_acc", "greedy_acc", "generated", "zero_adv_groups", "kl", "entropy", "resp_len", "clip_frac",
        "partial_clip_frac", "update_kl", "reward")


def llm_run(algo, setting, seed, **overrides):
    """在 DigitSum 上训练一次，只带回画图要用的列（每步一条记录）。"""
    task = DigitSumTask(**setting["task"])
    policy = TabularPolicy(task, seed=1234, **setting["prior"])
    history = train(make_config(algo, seed=seed, **overrides), verbose=False, task=task, policy=policy)[2]
    return [{key: record[key] for key in ("step",) + KEYS if key in record} for record in history]


def column(runs, key, fill=np.nan):
    """[种子, 步] 的数组；某一步没有这个量（例如动态采样没凑出任何一组、没有更新）时填 fill。"""
    return np.array([[record.get(key, fill) for record in run] for run in runs], dtype=float)


def samples_before(runs):
    """[种子, 步]：每条记录里的正确率是在"已经采样了多少条回答"之后测的（记录里的 generated 含这一步自己的采样）。"""
    generated = column(runs, "generated")
    return np.concatenate([np.zeros((len(runs), 1)), generated[:, :-1]], axis=1)


def rolling(values, window):
    """沿最后一维做"最近 window 个点"的滑动平均（忽略 nan）；返回 (去掉开头 window-1 个点后的下标, 平均值)。"""
    values = np.asarray(values, dtype=float)
    window = max(1, min(window, values.shape[-1]))
    stacked = np.stack([values[..., i:values.shape[-1] - window + 1 + i] for i in range(window)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.arange(window - 1, values.shape[-1]), np.nanmean(stacked, 0)


NAMES = {"reinforce": "REINFORCE", "rloo": "RLOO", "ppo": "PPO", "grpo": "GRPO", "dapo": "DAPO", "gspo": "GSPO",
         "gigpo": "GiGPO", "gipo": "GIPO"}


def seed_mean(values):
    """各种子的平均；某一步所有种子都没有这个量时为 nan。"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(values, 0)


def flat_state(task, prompt, pos, partial):
    return (prompt * task.max_len + pos) * (task.max_sum + 1) + partial


def greedy_accuracy(task, q):
    """按 argmax Q 逐 token 解码，答对的题目占比。"""
    correct = 0
    for prompt, target in enumerate(task.targets):
        partial = 0
        for pos in range(task.max_len):
            token = int(q[flat_state(task, prompt, pos, partial)].argmax())
            if token == task.eos:
                correct += partial == target
                break
            partial += token
    return correct / len(task.targets)


def value_control(method, setting, seed, episodes_per_prompt, alpha=.5, epsilon_end=.05, checkpoints=40):
    """把 DigitSum 当成普通的表格 MDP，用工程里的 MC / SARSA / Q-learning 更新从零学起。

    状态 =（题目, 位置, 已有数字和），动作 = 下一个 token；每条回答是一个回合，只有输出 EOS 时才有奖励。
    ε 在前一半回合从 1 线性降到 epsilon_end。返回 [(已采样的回答数, 贪心正确率)]。
    """
    task, rng = DigitSumTask(**setting["task"]), np.random.default_rng(seed)
    terminal = len(task.targets) * task.max_len * (task.max_sum + 1)
    q = np.zeros((terminal + 1, task.vocab))
    counts, curve = np.zeros_like(q, dtype=np.int64), []
    every = max(1, episodes_per_prompt // checkpoints)

    def act(state, epsilon):
        if rng.random() < epsilon:
            return int(rng.integers(task.vocab))
        return int(rng.choice(np.flatnonzero(q[state] == q[state].max())))

    for k in range(episodes_per_prompt):
        if k % every == 0:
            curve.append((k * len(task.targets), greedy_accuracy(task, q)))
        epsilon = epsilon_end + (1 - epsilon_end) * max(0., 1 - k / max(1, episodes_per_prompt * .5))
        for prompt, target in enumerate(task.targets):
            partial, trajectory = 0, []
            state = flat_state(task, prompt, 0, 0)
            action = act(state, epsilon)
            for pos in range(task.max_len):
                if action == task.eos:
                    reward, done, next_state = float(partial == target), True, terminal
                else:
                    partial += action
                    done = pos == task.max_len - 1                  # 到最大长度还没输出 EOS：回答被截断，得 0 分
                    reward, next_state = 0., terminal if done else flat_state(task, prompt, pos + 1, partial)
                next_action = 0 if done else act(next_state, epsilon)
                if method == "sarsa":
                    sarsa_update(q, state, action, reward, next_state, next_action, done, alpha, gamma=1.)
                elif method == "q-learning":
                    q_learning_update(q, state, action, reward, next_state, done, alpha, gamma=1.)
                else:
                    trajectory.append((state, action, reward))
                if done:
                    break
                state, action = next_state, next_action
            if method == "mc":
                first_visit_update(q, counts, trajectory, gamma=1.)
    curve.append((episodes_per_prompt * len(task.targets), greedy_accuracy(task, q)))
    return np.array(curve)


def dp_accuracy(setting, gamma=.99):
    """已知模型时直接做价值迭代：不需要任何采样。返回贪心正确率和扫描次数。"""
    task = DigitSumTask(**setting["task"])
    terminal = len(task.targets) * task.max_len * (task.max_sum + 1)
    model = {terminal: {a: [(1., terminal, 0., True)] for a in range(task.vocab)}}
    for prompt, target in enumerate(task.targets):
        for pos in range(task.max_len):
            for partial in range(task.max_sum + 1):
                moves = {task.eos: [(1., terminal, float(partial == target), True)]}
                for digit in range(task.n_digits):
                    done = pos == task.max_len - 1 or partial + digit > task.max_sum
                    moves[digit] = [(1., terminal if done else flat_state(task, prompt, pos + 1, partial + digit), 0., done)]
                model[flat_state(task, prompt, pos, partial)] = moves
    values, policy, residuals = value_iteration(model, terminal + 1, task.vocab, gamma)
    q = np.zeros((terminal + 1, task.vocab))
    q[np.arange(terminal + 1), policy] = 1.
    return greedy_accuracy(task, q), len(residuals)


# ---------------------------------------------------------------- 多步智能体任务（FrozenLake）：GRPO 与 GiGPO

LAKE = FrozenLake()
LAKE_NEXT = np.array([[LAKE.transition(s, a) for a in range(4)] for s in range(16)], dtype=float)   # [状态, 动作, (下一状态, 奖励, 终止)]
LAKE_SHORTEST = 6
LAKE_NOISE = (1, 64, 4096)       # "观测噪声"实验里每一步有多少种不同的观测


def lake_exact(logits, horizon, greedy=False):
    """策略的 (成功概率, 成功轨迹的平均步数)，按状态分布精确往前推，没有采样噪声。"""
    pi = np.eye(4)[logits.argmax(1)] if greedy else softmax(logits)
    stay, hit = np.zeros((16, 16)), np.zeros(16)
    for state in range(16):
        for action in range(4):
            next_state, reward, terminated = LAKE_NEXT[state, action]
            if terminated:
                hit[state] += pi[state, action] * reward
            else:
                stay[state, int(next_state)] += pi[state, action]
    reach, success, steps = np.eye(16)[0], 0., 0.
    for t in range(horizon):
        success += reach @ hit
        steps += (t + 1) * (reach @ hit)
        reach = reach @ stay
    return float(success), float(steps / max(success, 1e-12))


def group_normalize(x):
    """GRPO / GiGPO 用的组内标准化（与 exercises 里的 grpo_advantages 相同）。"""
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / (x.std(ddof=1) + 1e-6)


def lake_run(algo, seed, iters=60, n_groups=4, group_size=8, horizon=50, lr=.1, epochs=2, clip=.2, gamma=.95,
             omega=1., noise=1):
    """FrozenLake 上的组策略梯度。algo="grpo"：只有回合级优势；"gigpo"：再加步级优势。

    策略是 16×4 的 logits 表（初始均匀）。每次迭代从起点采 n_groups × group_size 条轨迹，
    回合回报 = 是否到达终点；损失是逐步的 PPO 裁剪目标，对所有步取平均。
    noise = k > 1 时，每一步的观测里多带一个 1..k 的随机"无关细节"，只有观测完全相同的步才归为一组——
    模拟文本观测里的时间戳、措辞差异：环境状态相同，观测却不相同。
    """
    rng = np.random.default_rng(seed)
    logits = np.zeros((16, 4))
    optimizer, records = TableAdam(logits.shape, lr), []
    n = n_groups * group_size
    for iteration in range(iters + 1):
        success, steps = lake_exact(logits, horizon)
        record = {"step": iteration, "episodes": iteration * n, "success": success, "steps_to_goal": steps,
                  "greedy_success": lake_exact(logits, horizon, greedy=True)[0]}
        records.append(record)
        if iteration == iters:
            break
        # ---- 采样（对轨迹向量化）
        states, actions = np.zeros((n, horizon), dtype=int), np.zeros((n, horizon), dtype=int)
        rewards, mask, old_logp = np.zeros((n, horizon)), np.zeros((n, horizon)), np.zeros((n, horizon))
        wasted = np.zeros((n, horizon), dtype=bool)
        lsm = log_softmax(logits)
        cumulative = np.exp(lsm).cumsum(1)
        state, alive = np.zeros(n, dtype=int), np.ones(n, dtype=bool)
        for t in range(horizon):
            action = (cumulative[state] > rng.random((n, 1))).argmax(1)
            moved = LAKE_NEXT[state, action]
            states[alive, t], actions[alive, t], rewards[alive, t] = state[alive], action[alive], moved[alive, 1]
            mask[alive, t], old_logp[alive, t] = 1., lsm[state, action][alive]
            wasted[alive, t] = (moved[:, 0] == state)[alive]            # 撞墙：状态没变，白走一步
            alive &= moved[:, 2] == 0
            state = moved[:, 0].astype(int)
            if not alive.any():
                break
        lengths = mask.sum(1).astype(int)
        observed = rng.integers(noise, size=(n, horizon)) if noise > 1 else np.zeros((n, horizon), dtype=int)
        # ---- 优势
        episode_return = rewards.sum(1)
        advantages, grouped = np.zeros((n, horizon)), np.zeros((n, horizon), dtype=bool)
        returns_to_go, running = np.zeros((n, horizon)), np.zeros(n)
        for t in reversed(range(horizon)):
            running = rewards[:, t] + gamma * running
            returns_to_go[:, t] = running
        for g in range(n_groups):
            rows = np.arange(g * group_size, (g + 1) * group_size)
            advantages[rows] = group_normalize(episode_return[rows])[:, None] * mask[rows]
            if algo == "gigpo":
                buckets = {}
                for row in rows:
                    for t in range(lengths[row]):
                        buckets.setdefault((states[row, t], observed[row, t]), []).append((row, t))
                for members in buckets.values():
                    if len(members) >= 2:
                        index = tuple(np.array(members).T)
                        advantages[index] += omega * group_normalize(returns_to_go[index])
                        grouped[index] = True
        valid = mask.astype(bool)
        won = (episode_return > 0)[:, None] & valid
        record.update({"grouped": float(grouped[valid].mean()),
                       # 成功轨迹里：撞墙的那些步 / 其余步 各自拿到的平均优势（这一批没有对应的步时为 nan）
                       "adv_wasted": float(advantages[won & wasted].mean()) if (won & wasted).any() else np.nan,
                       "adv_useful": float(advantages[won & ~wasted].mean()) if (won & ~wasted).any() else np.nan})
        # ---- 更新：逐步的 PPO 裁剪目标
        weight = mask / mask.sum()
        onehot = np.zeros((n, horizon, 4))
        np.put_along_axis(onehot, actions[..., None], 1., -1)
        for _ in range(epochs):
            lsm = log_softmax(logits)
            ratio = np.exp(lsm[states, actions] - old_logp)
            clipped = ((advantages > 0) & (ratio > 1 + clip)) | ((advantages < 0) & (ratio < 1 - clip))
            dlogp = np.where(clipped, 0., -ratio * advantages) * weight
            grad = np.zeros_like(logits)
            np.add.at(grad, states, dlogp[..., None] * (onehot - np.exp(lsm)[states]))
            optimizer.step(logits, grad)
    return records


# ---------------------------------------------------------------- 陈旧的回放数据（CartPole）：硬裁剪与 GIPO

def replay_run(seed, surrogate="clip", sigma=1., replay=32, steps=40000, rollout_steps=256, epochs=1, batch_size=64,
               lr=1e-3, clip=.2, gamma=.99, lam=.95, entropy_coef=.01, ratio_bounds=(1e-3, 1e3)):
    """CartPole 上的 actor-critic + 回放：每轮采 rollout_steps 步，在最近 replay 批数据上做 epochs 轮 minibatch 更新。

    重要性比值 ρ = π_θ(a|s) / μ(a|s)，μ 是采样那一刻的策略；优势每轮用当前 critic 重新算 GAE。
    每个样本的策略梯度是 -m·A·∇log π，三种代理目标只差乘子 m：
        clip   m = ρ，但 ρ 已经越过 [1-ε, 1+ε] 且优势还在往外推时 m = 0（PPO 的硬裁剪，只在这一侧归零）
        gauss  m = exp(-(log ρ)²/2σ²)·ρ（GIPO：ρ 离 1 越远权重越小，两侧对称，没有硬边界）
        none   m = ρ（不加限制的重要性采样）
    网络、critic、GAE、熵系数、梯度范数上限与实验 6 的 PPO 相同。replay=1、epochs=4 就是数据量小的 on-policy PPO。
    """
    rng, env = np.random.default_rng(seed), CartPole(seed)
    actor, critic = MLP((4, 64, 64, 2), .01, rng), MLP((4, 64, 64, 1), 1., rng)
    opt_actor, opt_critic = Adam(actor.theta.size, lr), Adam(critic.theta.size, lr)
    obs, t, episode_return = env.reset(), 0, 0.
    episodes, records, buffer, eye = [], [], [], np.eye(2)
    while t < steps:
        rows = {key: [] for key in ("obs", "actions", "rewards", "next_obs", "terminated", "truncated", "mu")}
        for _ in range(min(rollout_steps, steps - t)):
            lsm = log_softmax(actor.forward(obs[None])[0][0])
            action = int((np.exp(lsm).cumsum() > rng.random()).argmax())
            next_obs, reward, terminated, truncated = env.step(action)
            for key, item in zip(rows, (obs, action, reward, next_obs, terminated, truncated, lsm[action])):
                rows[key].append(item)
            t += 1
            episode_return += reward
            obs = next_obs
            if terminated or truncated:
                episodes.append((t, episode_return))
                obs, episode_return = env.reset(), 0.
        buffer = (buffer + [{key: np.asarray(value) for key, value in rows.items()}])[-replay:]
        advantages, returns = zip(*(gae(b["rewards"], critic.forward(b["obs"])[0][:, 0],
                                        critic.forward(b["next_obs"])[0][:, 0], b["terminated"], b["truncated"],
                                        gamma, lam) for b in buffer))
        data = {key: np.concatenate([b[key] for b in buffer]) for key in ("obs", "actions", "mu")}
        adv, returns = np.concatenate(advantages), np.concatenate(returns)
        adv = (adv - adv.mean()) / max(float(adv.std()), 1e-8)
        n = len(adv)
        age = len(buffer) - 1 - np.concatenate([np.full(len(b["actions"]), i) for i, b in enumerate(buffer)])
        fresh = buffer[-1]["obs"]
        before = log_softmax(actor.forward(fresh)[0])
        kept = np.ones(n)                    # 每个样本最近一次被用到时，相对"不加限制"保留了多少梯度：m / ρ
        for _ in range(epochs):
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                b = order[start:start + batch_size]
                m = len(b)
                logits, cache_actor = actor.forward(data["obs"][b])
                lsm = log_softmax(logits)
                p = np.exp(lsm)
                ratio, a = np.exp(lsm[np.arange(m), data["actions"][b]] - data["mu"][b]), adv[b]
                if surrogate == "clip":
                    trust = np.where(((a > 0) & (ratio > 1 + clip)) | ((a < 0) & (ratio < 1 - clip)), 0., 1.)
                elif surrogate == "gauss":
                    trust = np.exp(-.5 * (np.log(np.clip(ratio, *ratio_bounds)) / sigma) ** 2)
                elif surrogate == "none":
                    trust = np.ones(m)
                else:
                    raise ValueError(surrogate)
                kept[b] = trust
                entropy = -(p * lsm).sum(1, keepdims=True)
                d_logits = ((-trust * ratio * a / m)[:, None] * (eye[data["actions"][b]] - p)
                            + entropy_coef * p * (lsm + entropy) / m)
                value, cache_critic = critic.forward(data["obs"][b])
                g_actor, g_critic = clip_by_global_norm(
                    [actor.vjp(cache_actor, d_logits), critic.vjp(cache_critic, (value - returns[b, None]) / m)], .5)
                opt_actor.step(actor.theta, g_actor)
                opt_critic.step(critic.theta, g_critic)
        after = log_softmax(actor.forward(fresh)[0])
        old = age >= .75 * replay            # 缓冲区里最旧的四分之一
        records.append({"step": t, "kl": float(categorical_kl(before, after).mean()),
                        "kept_new": float(kept[age == 0].mean()),
                        "kept_old": float(kept[old].mean()) if len(buffer) == replay and old.any() else np.nan})
    return {"episodes": np.asarray(episodes, dtype=float).reshape(-1, 2), "records": records,
            "eval": greedy_eval(actor, seed, 10)}


# ---------------------------------------------------------------- 并行执行

RUNNERS = {"llm": llm_run, "value": value_control, "lake": lake_run, "replay": replay_run}


def execute(job):
    kind, args, kwargs = job
    return RUNNERS[kind](*args, **kwargs)


class Runner:
    """把一组 (名字 → 多个种子的任务) 交给进程池；每个任务自己用种子初始化随机数，结果与进程数无关。"""

    def __init__(self, workers, use_wandb=False):
        self.pool = ProcessPoolExecutor(workers) if workers > 1 else None
        self.use_wandb = use_wandb

    def __call__(self, label, kind, seeds, *args, **kwargs):
        started = time.perf_counter()
        jobs = [(kind, args + (seed,), kwargs) for seed in seeds]          # 各运行函数都把种子放在位置参数的最后
        results = list(self.pool.map(execute, jobs)) if self.pool else [execute(job) for job in jobs]
        print(f"  {label:<46s} {time.perf_counter() - started:5.1f}s", flush=True)
        if self.use_wandb:
            for seed, result in zip(seeds, results):
                upload(label, seed, kind, result)
        return results

    def close(self):
        if self.pool:
            self.pool.shutdown()


def upload(label, seed, kind, result):
    """--wandb：一次运行结束后，把它的逐步记录作为一个 wandb run 上传（项目 rl_algorithms_lab，组 group_po）。"""
    from ..llm_rl.train import wandb_logger
    records = result["records"] if isinstance(result, dict) else result
    if kind == "value":
        records = [{"step": i, "generated": int(samples), "greedy_acc": float(acc)} for i, (samples, acc) in enumerate(result)]
    log, finish = wandb_logger(f"{label} seed{seed}", {"label": label, "seed": seed, "kind": kind}, group="group_po")
    for index, record in enumerate(records):
        log({**{k: v for k, v in record.items() if v == v}, "step": index})        # v == v：去掉 nan
    finish()


# ---------------------------------------------------------------- 三组实验：只算数据

GROUP = 8                      # 对比图里每个 prompt 的回答数
CLASSIC = ("reinforce", "rloo", "ppo", "grpo")
SUCCESSORS = ("dapo", "gspo", "gigpo", "gipo")


def collect_compare(b, run):
    data = {"policy": {}, "value": {}, "samples_per_step": GROUP * len(STANDARD["task"]["targets"])}
    for algo in CLASSIC + SUCCESSORS:
        data["policy"][algo] = run(f"DigitSum，{NAMES[algo]}", "llm", b.seeds, algo, STANDARD, steps=b.steps,
                                   group_size=GROUP)
    budget = b.steps * GROUP          # 每道题的回答数与策略梯度方法相同
    for method in ("mc", "sarsa", "q-learning"):
        data["value"][method] = run(f"DigitSum，表格 {method}（从零学起）", "value", b.seeds, method, STANDARD,
                                    episodes_per_prompt=budget)
    data["dp"] = dp_accuracy(STANDARD)
    return data


def collect_defects(b, run):
    data = {}
    hard = dict(steps=b.steps_long, group_size=4)
    data["zero"] = {
        "grpo": run("零优势组：GRPO，每组 4 条", "llm", b.seeds, "grpo", STANDARD, **hard),
        "dynamic": run("零优势组：GRPO + 动态采样", "llm", b.seeds, "grpo", STANDARD, dynamic_sampling=True, **hard),
        "dapo": run("零优势组：DAPO", "llm", b.seeds, "dapo", STANDARD, **hard),
        "grpo16": run("零优势组：GRPO，每组 16 条", "llm", b.seeds, "grpo", STANDARD, steps=b.steps_long, group_size=16),
    }
    reuse = dict(steps=b.steps, group_size=GROUP, epochs=8, lr=.1, kl_coef=0.)     # 同一批数据用 8 轮，裁剪才会起作用
    data["token"] = {
        "grpo": run("长回答：GRPO，逐 token 裁剪", "llm", b.seeds, "grpo", LONG, **reuse),
        "gspo": run("长回答：GSPO，按回答裁剪", "llm", b.seeds, "gspo", LONG, **reuse),
    }
    data["lake"] = {algo: run(f"FrozenLake：{NAMES[algo]}", "lake", b.lake_seeds, algo, iters=b.lake_iters)
                    for algo in ("grpo", "gigpo")}
    data["replay"] = collect_replay(b, run, ("on_policy", "clip", "gipo"))
    return data


REPLAY_VARIANTS = {
    "on_policy": ("不回放：每轮只用新采的 256 步（PPO）", dict(replay=1, epochs=4)),
    "clip": ("回放 32 批 + 硬裁剪（PPO）", dict()),
    "gipo": ("回放 32 批 + 高斯权重（GIPO，σ = 1）", dict(surrogate="gauss")),
    "gipo_narrow": ("GIPO，σ = 0.5", dict(surrogate="gauss", sigma=.5)),
    "none": ("回放 32 批，不加任何限制", dict(surrogate="none")),
}
_REPLAY_CACHE = {}


def collect_replay(b, run, names):
    """CartPole 回放实验最耗时，defects 和 pits 两张图共用同一批运行。"""
    for name in names:
        key = (name, b.replay_seeds, b.replay_steps)
        if key not in _REPLAY_CACHE:
            label, kwargs = REPLAY_VARIANTS[name]
            _REPLAY_CACHE[key] = run(f"CartPole：{label}", "replay", b.replay_seeds, steps=b.replay_steps, **kwargs)
    return {name: _REPLAY_CACHE[(name, b.replay_seeds, b.replay_steps)] for name in names}


def collect_pits(b, run):
    data = {}
    hard = dict(steps=b.steps_long, group_size=4)
    data["dapo"] = {"grpo": run("采样成本：GRPO", "llm", b.seeds, "grpo", STANDARD, **hard),
                    "dapo": run("采样成本：DAPO", "llm", b.seeds, "dapo", STANDARD, **hard)}
    data["gspo"] = {"grpo": run("裁剪范围：GRPO（逐 token，0.2）", "llm", b.seeds, "grpo", LONG, steps=b.steps,
                                group_size=GROUP, kl_coef=0.)}
    for name, (low, high) in (("wide", (.2, .2)), ("preset", (.03, .04)), ("paper", (3e-4, 4e-4))):
        data["gspo"][name] = run(f"裁剪范围：GSPO（{low:g}, {high:g}）", "llm", b.seeds, "gspo", LONG, steps=b.steps,
                                 group_size=GROUP, clip_ratio=low, clip_ratio_high=high)
    data["lake"] = {"grpo": run("观测噪声：GRPO", "lake", b.lake_seeds, "grpo", iters=b.lake_iters)}
    for noise in LAKE_NOISE:
        data["lake"][noise] = run(f"观测噪声：GiGPO，每步 {noise} 种观测", "lake", b.lake_seeds, "gigpo",
                                  iters=b.lake_iters, noise=noise)
    data["replay"] = collect_replay(b, run, ("clip", "gipo", "gipo_narrow", "none"))
    return data


# ---------------------------------------------------------------- 作图

def figure(pyplot, rows, cols, title, subtitle):
    fig, axes = pyplot.subplots(rows, cols, figsize=(6.4 * cols, 4.9 * rows), constrained_layout=True, squeeze=False)
    fig.suptitle(title + "\n" + subtitle, fontsize=13)
    return fig, axes


def step_axis(runs):
    return np.arange(len(runs[0]) - 1)


def plot_compare(pyplot, data, b):
    fig, axes = figure(pyplot, 1, 3, "同一个玩具 LLM 任务（DigitSum，16 道题）上的对比",
                       "线 = 各种子的中位数，色带 = 最小–最大；颜色只用来区分算法")
    per_step = data["samples_per_step"]
    ax = axes[0, 0]
    for algo, color, style in (("grpo", BLUE, "-"), ("rloo", GREEN, "--"), ("reinforce", YELLOW, "-"), ("ppo", RED, "-")):
        runs = data["policy"][algo]
        label = {"reinforce": "REINFORCE（无 baseline）", "rloo": "RLOO", "ppo": "PPO（逐 token 的 critic）", "grpo": "GRPO"}[algo]
        band(ax, np.arange(len(runs[0])) * per_step, column(runs, "exact_acc"), color, label, style)
    finish(ax, "策略梯度一族：baseline 的不同选法", "已采样的回答数", "采样正确率（按策略分布精确计算）",
           legend="lower right", ylim=(0, 1.02))
    ax = axes[0, 1]
    for algo, color, style in (("grpo", GRAY, "--"), ("dapo", RED, "-"), ("gspo", YELLOW, "-"), ("gigpo", GREEN, "-"),
                               ("gipo", BLUE, "-")):
        runs = data["policy"][algo]
        label = {"grpo": "GRPO", "dapo": "DAPO（每步采样量是别人的数倍，见正文）", "gspo": "GSPO", "gigpo": "GiGPO",
                 "gipo": "GIPO（只取代理目标）"}[algo]
        band(ax, np.arange(len(runs[0])), column(runs, "exact_acc"), color, label, style)
    finish(ax, "GRPO 与四个后继（横轴是训练步，不是采样量）", "训练步", "采样正确率（按策略分布精确计算）",
           legend="lower right", ylim=(0, 1.02))
    ax = axes[0, 2]
    for method, color, label in (("mc", GREEN, "MC 控制"), ("q-learning", BLUE, "Q-learning"), ("sarsa", YELLOW, "SARSA")):
        curves = data["value"][method]
        band(ax, curves[0][:, 0], [curve[:, 1] for curve in curves], color, label + "（表格，从零学起）")
    runs = data["policy"]["grpo"]
    band(ax, np.arange(len(runs[0])) * per_step, column(runs, "greedy_acc"), GRAY, "GRPO（从预训练先验出发）", "--")
    ax.axhline(data["dp"][0], color=GRAY, linestyle=":", linewidth=1.2,
               label=f"DP：已知模型，{data['dp'][1]} 次扫描，不需要采样")
    finish(ax, "表格价值方法：把同一个任务当成普通 MDP", "已采样的回答数", "贪心解码的正确率", legend="lower right",
           ylim=(0, 1.02))
    return save(fig, "group_po_compare")


def plot_defects(pyplot, data, b):
    fig, axes = figure(pyplot, 2, 4, "GRPO 卡在哪，四个后继各改了什么",
                       "上排：现象　下排：从内部看原因　（红 = GRPO / 硬裁剪，蓝 = 后继的改法；线 = 中位数，色带 = 最小–最大）")
    # ---- 零优势组 → DAPO 的动态采样
    zero = data["zero"]
    x = step_axis(zero["grpo"])
    ax = axes[0, 0]
    band(ax, np.arange(len(x) + 1), column(zero["grpo"], "exact_acc"), RED, "GRPO（每组 4 条回答）")
    band(ax, np.arange(len(x) + 1), column(zero["dynamic"], "exact_acc"), BLUE, "GRPO + 动态采样")
    band(ax, np.arange(len(x) + 1), column(zero["dapo"], "exact_acc"), GREEN, "DAPO（再加 Clip-Higher、去掉 KL）", "--")
    finish(ax, "GRPO：全对 / 全错的组不产生梯度（→ DAPO）", "训练步", "采样正确率（精确）", legend="lower right",
           ylim=(0, 1.02))
    ax = axes[1, 0]
    band(ax, *rolling(column(zero["grpo"], "zero_adv_groups")[:, :-1], 10), RED, "每组 4 条回答")
    band(ax, *rolling(column(zero["grpo16"], "zero_adv_groups")[:, :-1], 10), YELLOW, "每组 16 条回答")
    finish(ax, "原因：大多数组的优势全是 0，等于白采样", "训练步", "优势全为 0 的组占比（最近 10 步平均）",
           legend="lower right", ylim=(0, 1.02))
    # ---- 逐 token 裁剪 → GSPO
    token = data["token"]
    x = step_axis(token["grpo"])
    ax = axes[0, 1]
    band(ax, np.arange(len(x) + 1), column(token["grpo"], "exact_acc"), RED, "GRPO：逐 token 的比值与裁剪")
    band(ax, np.arange(len(x) + 1), column(token["gspo"], "exact_acc"), BLUE, "GSPO：整条回答一个比值")
    finish(ax, "GRPO：逐 token 裁剪（→ GSPO）——这里没有复现出崩溃", "训练步", "采样正确率（精确）", legend="lower right",
           ylim=(0, 1.02))
    ax = axes[1, 1]
    band(ax, *rolling(column(token["grpo"], "partial_clip_frac", 0.)[:, :-1], 5), RED, "GRPO")
    band(ax, *rolling(column(token["gspo"], "partial_clip_frac", 0.)[:, :-1], 5), BLUE, "GSPO（按定义恒为 0）")
    finish(ax, "内部的区别：同一条回答里只有一部分 token 被裁剪", "训练步", "只被裁剪了一部分 token 的回答占比（最近 5 步平均）",
           legend="upper right", ylim=(-.02, None))
    # ---- 整条轨迹一个优势 → GiGPO
    lake = data["lake"]
    episodes = np.array([record["episodes"] for record in lake["grpo"][0]])
    ax = axes[0, 2]
    for algo, color, label in (("grpo", RED, "GRPO：整条轨迹一个优势"), ("gigpo", BLUE, "GiGPO：再加同状态内的步级优势")):
        greedy = np.mean([run[-1]["greedy_success"] for run in lake[algo]])
        band(ax, episodes, column(lake[algo], "steps_to_goal"), color, f"{label}（贪心解码成功率 {greedy:.2f}）")
    ax.axhline(LAKE_SHORTEST, color=GRAY, linestyle=":", linewidth=1.2, label="最短路：6 步")
    finish(ax, "GRPO：绕路和走直线拿到同样的优势（→ GiGPO）", "已采样的轨迹数", "成功轨迹的平均步数", legend="upper right",
           ylim=(5, 16))
    ax = axes[1, 2]
    for algo, color, label in (("grpo", RED, "GRPO"), ("gigpo", BLUE, "GiGPO")):
        for key, width, style, what in (("adv_wasted", 2, "-", "撞墙的那一步"), ("adv_useful", 1.3, "--", "其余的步")):
            index, values = rolling(seed_mean(column(lake[algo], key)[:, :-1]), 5)
            ax.plot(episodes[index], values, color=color, linewidth=width, linestyle=style, label=f"{label}：{what}")
    ax.axhline(0, color=GRAY, linewidth=.8)
    finish(ax, "原因：成功轨迹里，白走的一步拿到多少优势", "已采样的轨迹数", "平均优势（各种子平均，最近 5 次迭代）",
           legend="upper right")
    # ---- 硬裁剪 + 陈旧数据 → GIPO
    plot_replay_returns(axes[0, 3], data["replay"], (("on_policy", GRAY, "--"), ("clip", RED, "-"), ("gipo", BLUE, "-")),
                        "硬裁剪 + 回放：稳，但前期慢（→ GIPO）", b)
    ax = axes[1, 3]
    for name, color, label in (("clip", RED, "硬裁剪：仍有梯度的样本占比"), ("gipo", BLUE, "GIPO：高斯权重的平均值")):
        steps = np.array([record["step"] for record in data["replay"][name][0]["records"]])
        index, values = rolling([[r["kept_old"] for r in run["records"]] for run in data["replay"][name]], 5)
        band(ax, steps[index], values, color, label)
    finish(ax, "内部：缓冲区里最旧的四分之一数据，梯度保留了多少", "环境步数", "相对不加限制时保留的梯度（1 = 全部，最近 5 轮平均）",
           legend="lower right", ylim=(0, 1.05))
    return save(fig, "group_po_grpo_defects")


def plot_replay_returns(ax, replay, series, title, b):
    grid = np.linspace(0, b.replay_steps, 21)[1:]
    for name, color, style in series:
        band(ax, grid, [curve_on_grid(run["episodes"], grid) for run in replay[name]], color, REPLAY_VARIANTS[name][0],
             style)
    finish(ax, title, "环境步数", "训练回报（最近 20 回合平均）", legend="upper left", ylim=(0, 690),
           yticks=range(0, 501, 100))


def plot_pits(pyplot, data, b):
    fig, axes = figure(pyplot, 2, 4, "四个后继各自的坑",
                       "上排：现象　下排：从内部看原因　（红 / 黄 = 后继踩坑的设置，蓝 = 对照；线 = 中位数，色带 = 最小–最大）")
    # ---- DAPO：采样成本
    dapo = data["dapo"]
    ax = axes[0, 0]
    for name, color, label in (("grpo", BLUE, "GRPO"), ("dapo", RED, "DAPO（动态采样）")):
        runs = dapo[name]
        used, accuracy = samples_before(runs), column(runs, "exact_acc")
        grid = np.geomspace(64, used.max(), 120)
        band(ax, grid, [on_grid(u, a, grid) for u, a in zip(used, accuracy)], color, label)
    finish(ax, "DAPO：按采样量算，动态采样并不划算", "已采样的回答数（对数坐标）", "采样正确率（精确）",
           legend="lower right", xscale="log", ylim=(0, 1.02))
    ax = axes[1, 0]
    for name, color, label in (("grpo", BLUE, "GRPO：每步固定 64 条"), ("dapo", RED, "DAPO")):
        generated = column(dapo[name], "generated")
        band(ax, step_axis(dapo[name]), np.diff(generated, axis=1, prepend=0)[:, :-1], color, label)
    finish(ax, "原因：越到后期，越难凑满「有对有错」的组", "训练步", "这一步采样了多少条回答", legend="center right",
           ylim=(0, None))
    # ---- GSPO：裁剪范围
    gspo = data["gspo"]
    x = step_axis(gspo["grpo"])
    series = (("grpo", BLUE, "-", "GRPO：逐 token，ε = 0.2"), ("wide", YELLOW, "-", "GSPO，沿用 GRPO 的 0.2"),
              ("preset", GREEN, "--", "GSPO，(0.03, 0.04)（本工程默认）"), ("paper", RED, "-", "GSPO，照搬论文的 (3e-4, 4e-4)"))
    ax = axes[0, 1]
    for name, color, style, label in series:
        band(ax, np.arange(len(x) + 1), column(gspo[name], "exact_acc"), color, label, style)
    finish(ax, "GSPO：裁剪范围不能照搬，要按回答长度重新定", "训练步", "采样正确率（精确）", legend="lower right",
           ylim=(0, 1.02))
    ax = axes[1, 1]
    for name, color, style, label in series:
        band(ax, *rolling(column(gspo[name], "clip_frac", 0.)[:, :-1], 5), color, label, style)
    finish(ax, "原因：序列级比值是几何平均，量级与逐 token 比值不同", "训练步", "梯度被裁掉的 token 占比（最近 5 步平均）",
           legend="upper right", ylim=(-.02, .85))
    # ---- GiGPO：状态不重复
    lake = data["lake"]
    episodes = np.array([record["episodes"] for record in lake["grpo"][0]])
    series = (("grpo", GRAY, "--", "GRPO"),) + tuple(
        (noise, color, "-", "GiGPO，观测 = 状态" if noise == 1 else f"GiGPO，每步 {noise} 种观测")
        for noise, color in zip(LAKE_NOISE, (BLUE, YELLOW, RED)))
    ax = axes[0, 2]
    for name, color, style, label in series:
        band(ax, episodes, column(lake[name], "steps_to_goal"), color, label, style)
    ax.axhline(LAKE_SHORTEST, color=GRAY, linestyle=":", linewidth=1.2)
    finish(ax, "GiGPO：观测几乎不重复时，退回 GRPO", "已采样的轨迹数", "成功轨迹的平均步数", legend="upper right",
           ylim=(5, 16))
    ax = axes[1, 2]
    for name, color, style, label in series[1:]:
        band(ax, episodes[:-1], column(lake[name], "grouped")[:, :-1], color, label, style)
    finish(ax, "原因：找不到同伴的步，步级优势为 0", "已采样的轨迹数", "属于人数 ≥ 2 的状态组的步占比",
           legend={"loc": "center right", "bbox_to_anchor": (1., .62)}, ylim=(-.02, 1.05))
    # ---- GIPO：没有硬约束
    replay = data["replay"]
    series = (("clip", BLUE, "-"), ("gipo", RED, "-"), ("gipo_narrow", YELLOW, "-"), ("none", GREEN, "--"))
    plot_replay_returns(axes[0, 3], replay, series, "GIPO：前期更快，后期不如硬裁剪稳", b)
    ax = axes[1, 3]
    for name, color, style in series:
        steps = np.array([record["step"] for record in replay[name][0]["records"]])
        index, values = rolling([[r["kl"] for r in run["records"]] for run in replay[name]], 5)
        band(ax, steps[index], np.maximum(values, 1e-6), color, REPLAY_VARIANTS[name][0], style)
    finish(ax, "原因：高斯权重没有硬边界，单次更新能走很远", "环境步数", "更新前后策略的 KL（对数坐标，最近 5 轮平均）",
           legend="upper left", yscale="log", ylim=(1e-4, 3e3))
    return save(fig, "group_po_successor_pits")


# ---------------------------------------------------------------- 文字汇总（README 里的数字都来自这里）

def first_reaching(curve, threshold):
    hit = np.flatnonzero(np.asarray(curve) >= threshold)
    return int(hit[0]) if len(hit) else None


def describe_llm(label, runs):
    acc, generated, used = column(runs, "exact_acc"), column(runs, "generated"), samples_before(runs)
    reach = [first_reaching(a, .8) for a in acc]
    steps = [r for r in reach if r is not None]
    samples = [used[i, r] for i, r in enumerate(reach) if r is not None]
    tail = lambda key: np.nanmean(column(runs, key)[:, -11:-1])
    reach_text = (f"首次达到 0.8：第 {np.median(steps):.0f} 步、{np.median(samples):.0f} 条回答（{len(steps)}/{len(runs)} 个种子）"
                  if steps else "没有种子达到 0.8")
    print(f"  {label:<34s} 最终采样正确率 {np.median(acc[:, -1]):.3f}（各种子 {fmt(sorted(acc[:, -1]), 2)}），贪心 "
          f"{np.mean(column(runs, 'greedy_acc')[:, -1]):.2f}；{reach_text}；共采样 {generated[:, -1].mean():.0f} 条；"
          f"最后 10 步：KL(π‖π_ref) {tail('kl'):.2f}，熵 {tail('entropy'):.3f}，回答长度 {tail('resp_len'):.1f}")


def report_compare(data, b):
    print("\n对比（DigitSum 标准任务，每题每步 8 条回答）")
    for algo, runs in data["policy"].items():
        describe_llm(NAMES[algo], runs)
    for method, curves in data["value"].items():
        final = [curve[-1, 1] for curve in curves]
        reach = [curve[first_reaching(curve[:, 1], 1.), 0] if first_reaching(curve[:, 1], 1.) is not None else np.nan
                 for curve in curves]
        reached = [r for r in reach if np.isfinite(r)]
        print(f"  表格 {method:<28s} 最终贪心正确率 {np.mean(final):.2f}；贪心正确率首次到 1.00 时采样了 "
              f"{np.median(reached) if reached else np.nan:.0f} 条回答（{len(reached)}/{len(curves)} 个种子）")
    print(f"  DP（已知模型）：贪心正确率 {data['dp'][0]:.2f}，价值迭代 {data['dp'][1]} 次扫描，0 条采样")


def report_defects(data, b):
    print("\nGRPO 卡在哪")
    for name, label in (("grpo", "GRPO，每组 4 条"), ("dynamic", "GRPO + 动态采样"), ("dapo", "DAPO"),
                        ("grpo16", "GRPO，每组 16 条")):
        runs = data["zero"][name]
        zero = column(runs, "zero_adv_groups")[:, :-1]
        describe_llm(label, runs)
        print(f"  {'':<34s} 优势全为 0 的组：前 10 步 {zero[:, :10].mean():.2f}，最后 10 步 {zero[:, -10:].mean():.2f}")
    for name, label in (("grpo", "长回答，GRPO"), ("gspo", "长回答，GSPO")):
        runs = data["token"][name]
        describe_llm(label, runs)
        print(f"  {'':<34s} 被裁剪的 token 占比 {np.nanmean(column(runs, 'clip_frac')):.3f}；只被裁剪了一部分 token 的回答占比 "
              f"{np.nanmean(column(runs, 'partial_clip_frac')):.3f}（最大 {np.nanmax(column(runs, 'partial_clip_frac')):.2f}）；"
              f"单步更新 KL 平均 {np.nanmean(column(runs, 'update_kl')):.4f}、最大 {np.nanmax(column(runs, 'update_kl')):.3f}")
    describe_lake(data["lake"], ("grpo", "gigpo"))
    describe_replay(data["replay"], b)


def describe_lake(lake, names):
    for name in names:
        runs = lake[name]
        final = lambda key: np.array([run[-1][key] for run in runs])
        success = column(runs, "success")
        reach = [first_reaching(s, .9) for s in success]
        print(f"  FrozenLake {NAMES.get(name, f'GiGPO，{name} 种观测'):<18s} 采样成功率 {final('success').mean():.3f}，成功轨迹平均步数 {final('steps_to_goal').mean():.1f}"
              f"（各种子 {final('steps_to_goal').min():.1f}–{final('steps_to_goal').max():.1f}），贪心解码成功率 "
              f"{final('greedy_success').mean():.2f}；成功率首次到 0.9：第 {np.median([r if r is not None else np.inf for r in reach]):.0f} 次迭代；"
              f"撞墙步 / 其余步的平均优势 {np.nanmean(column(runs, 'adv_wasted')[:, :-1]):+.2f} / "
              f"{np.nanmean(column(runs, 'adv_useful')[:, :-1]):+.2f}；有同伴的步占比 {np.nanmean(column(runs, 'grouped')[:, :-1]):.2f}")


def describe_replay(replay, b):
    grid = np.linspace(0, b.replay_steps, 21)[1:]
    marks = [len(grid) // 4 - 1, len(grid) // 2 - 1, 3 * len(grid) // 4 - 1, len(grid) - 1]
    print(f"  CartPole 回放（训练回报的中位数，依次在 {fmt(grid[marks])} 步）")
    for name, runs in replay.items():
        curves = np.array([curve_on_grid(run["episodes"], grid) for run in runs])
        kl = np.array([[r["kl"] for r in run["records"]] for run in runs])
        old = np.array([[r["kept_old"] for r in run["records"]] for run in runs])
        print(f"  {REPLAY_VARIANTS[name][0]:<34s} {fmt(quantile(curves, .5)[marks])}；最后各种子 {fmt(curves[:, -1])}，"
              f"后一半里各种子的最低点 {fmt(np.nanmin(curves[:, len(grid) // 2:], 1))}；贪心评估 {fmt([run['eval'] for run in runs])}；"
              f"单次更新 KL 中位 {np.median(kl):.4f}、最大 {kl.max():.2f}、超过 0.05 的占 {np.mean(kl > .05):.0%}；"
              f"最旧四分之一数据保留的梯度 {float(seed_mean(old.reshape(-1, 1))[0]):.2f}")


def report_pits(data, b):
    print("\n后继各自的坑")
    for name, label in (("grpo", "GRPO"), ("dapo", "DAPO")):
        runs = data["dapo"][name]
        per_step = np.diff(column(runs, "generated"), axis=1, prepend=0)[:, :-1]
        describe_llm(label, runs)
        print(f"  {'':<34s} 每步采样：前 10 步平均 {per_step[:, :10].mean():.0f} 条，最后 10 步平均 {per_step[:, -10:].mean():.0f} 条")
    budget = column(data["dapo"]["grpo"], "generated")[:, -1].mean()
    for name, label in (("grpo", "GRPO"), ("dapo", "DAPO")):
        runs = data["dapo"][name]
        acc, used = column(runs, "exact_acc"), samples_before(runs)
        at_budget = [a[np.searchsorted(u, budget, side="right") - 1] for a, u in zip(acc, used)]
        print(f"  {label}：采样量为 {budget:.0f} 条时的采样正确率（中位数）{np.median(at_budget):.3f}")
    for name, label in (("grpo", "长回答，GRPO ε=0.2"), ("wide", "GSPO (0.2, 0.2)"), ("preset", "GSPO (0.03, 0.04)"),
                        ("paper", "GSPO (3e-4, 4e-4)")):
        runs = data["gspo"][name]
        acc = column(runs, "exact_acc")
        describe_llm(label, runs)
        print(f"  {'':<34s} 第 25 / 50 / 100 步的采样正确率 {fmt(np.median(acc, 0)[[min(k, acc.shape[1] - 1) for k in (25, 50, 100)]], 3)}；"
              f"被裁剪的 token 占比 {np.nanmean(column(runs, 'clip_frac')):.3f}")
    describe_lake(data["lake"], ("grpo",) + LAKE_NOISE)
    describe_replay(data["replay"], b)


PARTS = {"compare": (collect_compare, plot_compare, report_compare),
         "defects": (collect_defects, plot_defects, report_defects),
         "pits": (collect_pits, plot_pits, report_pits)}


def budget(seeds=(0, 1, 2, 3, 4), steps=150, steps_long=200, lake_seeds=tuple(range(12)), lake_iters=60,
           replay_seeds=(0, 1, 2, 3, 4), replay_steps=40000):
    return SimpleNamespace(**locals())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=tuple(PARTS), nargs="+", default=list(PARTS), help="只生成其中几张图")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="并行进程数")
    parser.add_argument("--wandb", action="store_true", help="每次运行结束后把逐步指标上传到 wandb（需先安装并登录）")
    args = parser.parse_args()
    b, run = budget(), Runner(args.workers, args.wandb)
    pyplot = plt()
    setup(pyplot)
    for part in args.only:
        collect, plot, report = PARTS[part]
        print(f"\n== {part}")
        data = collect(b, run)
        report(data, b)
        plot(pyplot, data, b)
    run.close()


if __name__ == "__main__":
    main()
