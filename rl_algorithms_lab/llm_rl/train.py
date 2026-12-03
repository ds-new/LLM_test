"""LLM 风格的 RL 训练循环：REINFORCE / RLOO / GRPO / PPO 在同一个可验证奖励任务上对比，
另有 GRPO 的四个后继：DAPO、GSPO、GiGPO、GIPO。

    # 四种算法对比（几秒钟，输出曲线与样例回答）
    python -m rl_algorithms_lab.llm_rl.train --compare

    # 单独训练，并调整关键超参
    python -m rl_algorithms_lab.llm_rl.train --algo grpo --group-size 4 --kl-coef 0.05
    python -m rl_algorithms_lab.llm_rl.train --compare --agg-mode seq-mean-token-sum

    # 做完 exercises 阶段 6/7 后，用你自己写的 GRPO/RLOO 优势、GAE、KL 估计器训练
    python -m rl_algorithms_lab.llm_rl.train --compare --use-my-exercises

    # GRPO 的后继（--algo 会带上各自论文里的默认设置，见 PRESETS；命令行里写了的参数优先）
    python -m rl_algorithms_lab.llm_rl.train --algo dapo     # Clip-Higher + 动态采样 + token 级损失，不加 KL
    python -m rl_algorithms_lab.llm_rl.train --algo gspo     # 整条回答一个重要性比值，序列级裁剪
    python -m rl_algorithms_lab.llm_rl.train --algo gigpo    # 回合级优势 + 同一状态内的步级优势
    python -m rl_algorithms_lab.llm_rl.train --algo gipo --replay 4   # 高斯信任权重代替硬裁剪，配合回放旧数据
    python -m rl_algorithms_lab.llm_rl.train --algo dapo --wandb      # 把每一步的指标同步到 wandb（需先安装并登录）

一次训练迭代（与 verl 的 PPO/GRPO trainer 结构一致）：
    1. rollout：对每个 prompt 采样 G 条回答，记下 old_log_prob           （actor_rollout_ref.rollout.n = G）
    2. ref：在参考策略下计算 ref_log_prob                                 （ref worker）
    3. reward：规则判定 0/1                                              （reward function / RLVR）
    4. advantage：REINFORCE / RLOO / GRPO（组内）或 GAE（token 级 critic）  （algorithm.adv_estimator）
    5. update：若干 epoch × mini-batch 的 PPO-clip 更新，KL 作为 loss 或作为 reward 惩罚

四个后继各自只改其中一处（它们与 GRPO 的对比和各自的失败曲线见 experiments/group_po.py）：
    DAPO   第 1 步：只保留"有对有错"的组，不够就继续采样（动态采样）；第 5 步：裁剪上界放宽（Clip-Higher）、去掉 KL
    GSPO   第 5 步：重要性比值从逐 token 换成整条回答的几何平均，裁剪也按整条回答
    GiGPO  第 4 步：在组内优势之外，再把访问过同一状态的 token 归为一组，比较它们之后的折扣回报
    GIPO   第 5 步：硬裁剪换成高斯信任权重 exp(-(log ρ)²/2σ²)；配合 --replay 重复使用最近几批旧数据
           （论文里 GIPO 配的是 critic 和回放缓冲区，这里只取它的代理目标，优势仍用组内优势）
"""
import argparse
import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from . import losses
from .policy import Adam, TabularPolicy, success_probability
from .task import DigitSumTask

ALGOS = ("reinforce", "rloo", "grpo", "ppo")            # --compare 对比的四种
SUCCESSORS = ("dapo", "gspo", "gigpo", "gipo")          # GRPO 的后继
ALL_ALGOS = ALGOS + SUCCESSORS
GROUP_ALGOS = ("rloo", "grpo") + SUCCESSORS             # 用同一个 prompt 的多条回答构造 baseline
# 各后继相对 LLMRLConfig 默认值（即本工程的 GRPO 设置）的改动
PRESETS = {
    "dapo": {"clip_ratio_high": .28, "kl_coef": 0., "dynamic_sampling": True},
    # GSPO 论文的裁剪范围是 (3e-4, 4e-4)，对应几千个 token 的回答；这里的回答只有几个到十几个 token，放大了 100 倍
    "gspo": {"clip_ratio": .03, "clip_ratio_high": .04, "kl_coef": 0.},
    "gigpo": {"step_adv_weight": 1.},
    "gipo": {"kl_coef": 0.},
}


@dataclass
class LLMRLConfig:
    algo: str = "grpo"
    steps: int = 200
    group_size: int = 8              # 每个 prompt 的回答数 G
    lr: float = .05
    critic_lr: float = .1
    clip_ratio: float = .2
    kl_coef: float = .01             # grpo/rloo/reinforce：KL 作为 loss；ppo：KL 作为 reward 惩罚
    kl_type: str = "k3"              # 作为 loss 时的估计器：k1 / k2 / k3(low_var_kl)
    entropy_coef: float = 0.
    agg_mode: str = "token-mean"
    epochs: int = 2                  # 同一批数据重复使用的轮数（ppo_epochs）
    minibatches: int = 2
    gamma: float = 1.
    lam: float = 1.
    temperature: float = 1.
    reward_shift: float = 0.         # 给所有奖励加常数：baseline 方法不受影响，REINFORCE 会变慢
    seed: int = 0
    clip_ratio_high: float = 0.      # 裁剪上界 1+ε_high；0 = 与 clip_ratio 相同。DAPO 的 Clip-Higher：0.28
    surrogate: str = "auto"          # clip / seq-clip / gauss / none；auto：gspo→seq-clip，gipo→gauss，其余 clip
    gipo_sigma: float = 1.           # GIPO 高斯信任权重的宽度 σ
    dynamic_sampling: bool = False   # DAPO：丢掉全对 / 全错的组，继续采样直到凑满一个 batch
    max_resample: int = 10           # 动态采样每一步最多采样多少轮
    step_adv_weight: float = 0.      # GiGPO 的 ω：优势 = 回合级 + ω·步级；0 = 不用步级优势
    step_gamma: float = .95          # GiGPO 步级回报的折扣
    anchor: str = "state"            # GiGPO 按什么把 token 归为一组：state =（位置, 已有数字和）；history = 完全相同的前缀
    replay: int = 1                  # 每步在最近几批数据上更新；1 = 只用刚采的这一批（on-policy）

    def __post_init__(self):
        if self.algo not in ALL_ALGOS:
            raise ValueError(f"algo must be one of {ALL_ALGOS}")
        if self.group_size < 2 and self.algo in GROUP_ALGOS:
            raise ValueError("group-based estimators need group_size >= 2")
        if self.surrogate == "auto":
            self.surrogate = {"gspo": "seq-clip", "gipo": "gauss"}.get(self.algo, "clip")
        if self.surrogate not in losses.SURROGATES or self.anchor not in ("state", "history"):
            raise ValueError("unknown surrogate or anchor")
        if self.algo not in GROUP_ALGOS and (self.dynamic_sampling or self.step_adv_weight or self.replay > 1):
            raise ValueError("dynamic sampling, step-level advantages and replay need a group-based algorithm")


def make_config(algo, **overrides):
    """某个算法的默认配置：LLMRLConfig 的默认值 + PRESETS[algo]，再叠加调用者给的参数。"""
    return LLMRLConfig(**{**PRESETS.get(algo, {}), "algo": algo, **overrides})


def load_components(use_my_exercises):
    """优势/KL 等组件：默认用参考实现；--use-my-exercises 时换成你在 exercises/ 里写的版本。"""
    if use_my_exercises:
        from ..exercises.check import run
        needed = {"E6.1", "E7.1", "E7.2", "E7.3"}
        missing = [f"{row[0]} {row[4]}" for row in run() if row[0] in needed and row[5] != "pass"]
        if missing:
            raise SystemExit("--use-my-exercises 需要先通过这些练习：" + "、".join(missing))
        from ..exercises import deep, llm
        return {"grpo": llm.grpo_advantages, "rloo": llm.rloo_advantages, "gae": deep.gae,
                "kl": llm.kl_estimators}
    from ..exercises import _solutions as ref
    return {"grpo": ref.grpo_advantages, "rloo": ref.rloo_advantages, "gae": ref.gae,
            "kl": ref.kl_estimators}


def compute_advantages(config, rollout, rewards, old_logp, ref_logp, critic, comp):
    """返回 (逐 token 优势 [B,L], 价值目标 [B,L] 或 None, 统计量)。"""
    B, L = rollout.tokens.shape
    mask = rollout.mask
    G = config.group_size
    stats = {}
    if config.algo == "reinforce" or config.algo in GROUP_ALGOS:
        if config.algo == "reinforce":
            seq_adv = rewards.copy()
        else:
            groups = rewards.reshape(-1, G)
            estimator = comp["rloo" if config.algo == "rloo" else "grpo"]     # 后继算法都沿用 GRPO 的组内标准化
            seq_adv = np.concatenate([estimator(g) for g in groups])
            stats["zero_adv_groups"] = float(np.mean(groups.std(1) == 0))
        adv = seq_adv[:, None] * mask
        if config.step_adv_weight:
            step_adv, grouped = step_advantages(rollout, rewards, G, config.step_gamma, config.anchor, comp["grpo"])
            adv = adv + config.step_adv_weight * step_adv
            stats["step_grouped"] = float(grouped[mask.astype(bool)].mean())  # 有多少 token 找到了同状态的同伴
        return adv, None, stats

    # PPO：token 级奖励 = -β·KL_t（逐 token）+ 末 token 的结果奖励；critic 给出每个前缀的价值
    k1, _, _ = comp["kl"](old_logp, ref_logp)
    token_rewards = -config.kl_coef * k1 * mask
    last = (mask.sum(1) - 1).astype(int)
    token_rewards[np.arange(B), last] += rewards
    positions = np.broadcast_to(np.arange(L), (B, L))
    values = critic[rollout.prompt_ids[:, None], positions, rollout.partial] * mask
    next_values = np.concatenate([values[:, 1:], np.zeros((B, 1))], 1) * np.concatenate(
        [mask[:, 1:], np.zeros((B, 1))], 1)
    advantages, returns = np.zeros((B, L)), np.zeros((B, L))
    for b in range(B):
        n = int(mask[b].sum())
        terminated = np.zeros(n, bool)
        terminated[-1] = True                 # 回答结束 = 回合终止
        adv, ret = comp["gae"](token_rewards[b, :n], values[b, :n], next_values[b, :n], terminated,
                               np.zeros(n, bool), config.gamma, config.lam)
        advantages[b, :n], returns[b, :n] = adv, ret
    valid = mask.astype(bool)
    mean, std = advantages[valid].mean(), advantages[valid].std()
    advantages = (advantages - mean) / (std + 1e-8) * mask    # 优势白化（verl: masked_whiten）
    stats["value_mean"] = float(values[valid].mean())
    stats["kl_reward"] = float((-config.kl_coef * k1 * mask).sum(1).mean())   # 每条回答从奖励中扣掉的 β·KL
    return advantages, returns, stats


def step_advantages(rollout, rewards, group_size, gamma, anchor, normalize):
    """GiGPO 的步级相对优势 A^S。返回 (A^S [B,L], 该 token 是否属于人数 ≥ 2 的状态组 [B,L])。

    同一个 prompt 的 G 条回答里，凡是从同一个状态出发的 token 归为一组（anchor state group），
    比较它们各自之后的折扣回报 R_t = γ^(到结尾还剩的步数)·R，在组内做与 GRPO 相同的标准化。
    不需要额外采样：分组用的就是已有的这批回答。只有自己一个人的状态，A^S = 0。
    """
    B, L = rollout.tokens.shape
    lengths = rollout.mask.sum(1).astype(int)
    returns_to_go = rewards[:, None] * gamma ** np.clip(lengths[:, None] - 1 - np.arange(L), 0, None) * rollout.mask
    adv, grouped = np.zeros((B, L)), np.zeros((B, L), dtype=bool)
    for start in range(0, B, group_size):
        buckets = {}
        for b in range(start, start + group_size):
            for pos in range(lengths[b]):
                key = (pos, int(rollout.partial[b, pos])) if anchor == "state" else tuple(rollout.tokens[b, :pos])
                buckets.setdefault(key, []).append((b, pos))
        for members in buckets.values():
            if len(members) >= 2:
                index = tuple(np.array(members).T)
                adv[index] = normalize(returns_to_go[index])
                grouped[index] = True
    return adv, grouped


def subset(rollout, index):
    from .policy import Rollout
    return Rollout(rollout.prompt_ids[index], rollout.tokens[index], rollout.mask[index],
                   rollout.partial[index], rollout.logp[index])


def concat(rollouts):
    from .policy import Rollout
    return Rollout(*(np.concatenate([getattr(r, name) for r in rollouts])
                     for name in ("prompt_ids", "tokens", "mask", "partial", "logp")))


def informative_groups(config, policy, task, rng, rollout, correct):
    """DAPO 的动态采样：只留下"有对有错"的组；不够一个 batch 就继续对全部 prompt 采样，最多 max_resample 轮。

    返回 (留下的 rollout 或 None, 对应的 0/1 结果, 这一步一共生成了多少条回答)。
    """
    G, wanted = config.group_size, len(correct)
    kept, kept_correct, generated = [], [], 0
    for round_index in range(config.max_resample):
        if round_index:
            rollout = policy.sample(rollout.prompt_ids, rng, temperature=config.temperature)
            correct = task.reward(rollout.prompt_ids, rollout.tokens, rollout.mask)
        generated += len(correct)
        n_correct = correct.reshape(-1, G).sum(1)
        index = (np.flatnonzero((n_correct > 0) & (n_correct < G))[:, None] * G + np.arange(G)).ravel()
        kept.append(subset(rollout, index))
        kept_correct.append(correct[index])
        if sum(map(len, kept_correct)) >= wanted:
            break
    kept, kept_correct = concat(kept), np.concatenate(kept_correct)
    if not len(kept_correct):
        return None, kept_correct, generated
    return subset(kept, np.arange(min(wanted, len(kept_correct)))), kept_correct[:wanted], generated


def train(config, use_my_exercises=False, verbose=True, task=None, policy=None, on_step=None):
    """policy：从哪个"预训练模型"出发（默认 TabularPolicy(task, seed=1234)）；on_step(record, policy)：每步回调。"""
    comp = load_components(use_my_exercises)
    task = task or DigitSumTask()
    rng = np.random.default_rng(config.seed)
    policy = policy.copy() if policy is not None else TabularPolicy(task, seed=1234)   # 所有算法从同一个模型出发
    reference = policy.copy()
    optimizer = Adam(policy.logits.shape, config.lr)
    critic = np.zeros(policy.logits.shape[:-1])
    critic_optimizer = Adam(critic.shape, config.critic_lr)
    all_prompts = np.arange(len(task.targets))
    history, buffer, generated = [], [], 0
    for step in range(config.steps + 1):
        # ---- 评估：每个 prompt 贪心解码一次（相当于 temperature=0 的 pass@1）
        greedy = policy.sample(all_prompts, rng, greedy=True)
        greedy_acc = float(task.reward(all_prompts, greedy.tokens, greedy.mask).mean())
        exact_acc = float(success_probability(policy).mean())      # 采样正确率的精确值（期望），比贪心正确率平滑
        if step == config.steps:
            history.append({"step": step, "greedy_acc": greedy_acc, "exact_acc": exact_acc, "generated": generated})
            break
        # ---- 1. rollout
        prompt_ids = np.repeat(all_prompts, config.group_size)
        sampled = rollout = policy.sample(prompt_ids, rng, temperature=config.temperature)
        correct = sampled_correct = task.reward(prompt_ids, rollout.tokens, rollout.mask)
        zero_adv_groups = float(np.mean(correct.reshape(-1, config.group_size).std(1) == 0))
        if config.dynamic_sampling:
            rollout, correct, n_generated = informative_groups(config, policy, task, rng, rollout, correct)
        else:
            n_generated = len(prompt_ids)
        generated += n_generated
        update_stats, adv_stats = [], {}
        logits_before = policy.token_logits(sampled)
        if rollout is not None:
            prompt_ids = rollout.prompt_ids
            old_logp = rollout.logp if config.temperature == 1. else policy.log_probs(rollout)
            # ---- 2. 参考策略 log prob；3. 奖励
            ref_logp = reference.log_probs(rollout)
            rewards = correct + config.reward_shift
            # ---- 4. 优势
            adv, returns, adv_stats = compute_advantages(config, rollout, rewards, old_logp, ref_logp, critic, comp)
            # ---- 5. 多轮 mini-batch 更新；replay > 1 时连同最近几批旧数据一起用（旧数据的 old_logp 是当时的采样概率）
            if config.replay > 1:
                buffer = (buffer + [(rollout, old_logp, ref_logp, adv)])[-config.replay:]
                rollout, old_logp, ref_logp, adv = (concat([b[0] for b in buffer]),
                                                    *(np.concatenate([b[i] for b in buffer]) for i in (1, 2, 3)))
            B = len(rollout.prompt_ids)
            n_minibatches = config.minibatches * (len(buffer) if config.replay > 1 else 1)
            for _ in range(config.epochs):
                for index in np.array_split(rng.permutation(B), n_minibatches):
                    mb = subset(rollout, index)
                    kl_in_loss = 0. if config.algo == "ppo" else config.kl_coef
                    loss, grad_logits, s = losses.actor_loss_and_grad(
                        policy.token_logits(mb), mb.tokens, mb.mask, old_logp[index], ref_logp[index], adv[index],
                        config.clip_ratio, kl_in_loss, config.kl_type, config.entropy_coef, config.agg_mode,
                        config.clip_ratio_high or None, config.surrogate, config.gipo_sigma)
                    optimizer.step(policy.logits, policy.scatter_grad(mb, grad_logits))
                    s["actor_loss"] = loss
                    if config.algo == "ppo":    # critic：0.5·(V - return)² 的 token-mean
                        L = mb.tokens.shape[1]
                        pos = np.broadcast_to(np.arange(L), mb.tokens.shape)
                        idx = (np.broadcast_to(mb.prompt_ids[:, None], mb.tokens.shape), pos, mb.partial)
                        v = critic[idx]
                        g = np.zeros_like(critic)
                        np.add.at(g, idx, (v - returns[index]) * mb.mask / mb.mask.sum())
                        s["critic_loss"] = float(.5 * ((v - returns[index]) ** 2 * mb.mask).sum() / mb.mask.sum())
                        critic_optimizer.step(critic, g)
                    update_stats.append(s)
        # 监控量都在这一步最先采到的那批回答上算（动态采样时它没有经过筛选）
        mask = sampled.mask
        record = {
            "step": step, "greedy_acc": greedy_acc, "reward": float(sampled_correct.mean()),
            "kl": losses.exact_kl(policy.token_logits(sampled), reference.token_logits(sampled), mask),
            "entropy": losses.entropy_of(policy.token_logits(sampled), mask),
            "resp_len": float(sampled.lengths.mean()), "exact_acc": exact_acc,
            # 这一步更新让策略移动了多远：KL(更新前‖更新后)，在这批回答经过的状态上平均
            "update_kl": losses.exact_kl(logits_before, policy.token_logits(sampled), mask),
            "generated": generated, "used_groups": 0 if rollout is None else len(correct) // config.group_size,
        }
        if update_stats:
            record.update({
                "clip_frac": float(np.mean([s["clip_frac"] for s in update_stats])),
                "ratio_max": float(np.max([s["ratio_max"] for s in update_stats])),
                "pg_weight": float(np.mean([s["pg_weight"] for s in update_stats])),
                "partial_clip_frac": float(np.mean([s["partial_clip_frac"] for s in update_stats])),
                # 损失各项：本步所有 epoch × minibatch 的平均；actor_loss = pg_loss + kl_term + entropy_term
                **{key: float(np.mean([s[key] for s in update_stats]))
                   for key in ("actor_loss", "pg_loss", "kl_term", "entropy_term", "critic_loss")
                   if key in update_stats[0]},
                **adv_stats})
        if config.algo in GROUP_ALGOS:
            record["zero_adv_groups"] = zero_adv_groups
        history.append(record)
        if on_step:
            on_step(record, policy)
        if verbose and (step % 25 == 0 or step == config.steps - 1):
            print(f"  [{config.algo}] step {step:3d}  reward {record['reward']:.3f}  greedy_acc {greedy_acc:.3f}  "
                  f"KL {record['kl']:.4f}  len {record['resp_len']:.2f}  clip {record.get('clip_frac', 0.):.3f}",
                  flush=True)
    return policy, reference, history


def sample_text(task, policy, rng, n=3):
    lines = []
    for prompt_id in range(len(task.targets)):
        r = policy.sample(np.full(n, prompt_id), rng)
        ok = task.reward(r.prompt_ids, r.tokens, r.mask)
        answers = "; ".join(f"[{task.decode(t, m)}]{'✓' if o else '✗'}" for t, m, o in zip(r.tokens, r.mask, ok))
        lines.append(f"t={task.targets[prompt_id]:2d}: {answers}")
    return "\n".join(lines)


def write_history(path, history):
    keys = list(dict.fromkeys(k for row in history for k in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(history)


def plot(histories, path, title):
    from ..experiments._common import plt, smooth
    pyplot = plt()
    panels = (("reward", "train reward (sampled)"), ("greedy_acc", "greedy accuracy"),
              ("kl", "KL(π‖π_ref)"), ("resp_len", "response length"), ("entropy", "entropy"),
              ("clip_frac", "clip fraction"))
    fig, axes = pyplot.subplots(2, 3, figsize=(15, 7.5), constrained_layout=True)
    for ax, (key, label) in zip(axes.flat, panels):
        for name, history in histories.items():
            rows = [r for r in history if key in r]
            y = [r[key] for r in rows]
            if key in ("reward", "clip_frac", "entropy"):
                y = smooth(y, 5)
            ax.plot(np.arange(len(y)), y, label=name)
        ax.set(title=label, xlabel="training step")
    axes[0, 0].legend()
    fig.suptitle(title)
    fig.savefig(path, dpi=130)
    pyplot.close(fig)


def wandb_logger(name, config, group="llm_rl"):
    """--wandb：把每一步的指标同步到 wandb（项目 rl_algorithms_lab）。返回 (on_step 回调, 结束函数)。"""
    try:
        import wandb
    except ImportError as error:
        raise SystemExit("--wandb 需要先安装并登录 wandb：pip install wandb && wandb login") from error
    run = wandb.init(project="rl_algorithms_lab", group=group, name=name, config=config, reinit=True)
    return (lambda record, policy=None: run.log(record, step=record["step"])), run.finish


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algo", choices=ALL_ALGOS, default="grpo")
    parser.add_argument("--compare", action="store_true", help="依次训练 REINFORCE / RLOO / GRPO / PPO 并画在一起")
    parser.add_argument("--use-my-exercises", action="store_true")
    parser.add_argument("--wandb", action="store_true", help="把每一步的指标同步到 wandb（需先 pip install wandb 并登录）")
    parser.add_argument("--output", type=Path)
    # 只收集命令行里实际写了的参数：没写的用 LLMRLConfig 的默认值，再叠加该算法的 PRESETS
    for name, value in asdict(LLMRLConfig()).items():
        if name == "algo":
            continue
        flag, extra = "--" + name.replace("_", "-"), {"default": argparse.SUPPRESS, "help": f"默认 {value}"}
        if name == "agg_mode":
            parser.add_argument(flag, choices=("token-mean", "seq-mean-token-mean", "seq-mean-token-sum"), **extra)
        elif name == "kl_type":
            parser.add_argument(flag, choices=("k1", "k2", "k3"), **extra)
        elif name == "surrogate":
            parser.add_argument(flag, choices=("auto",) + losses.SURROGATES, **extra)
        elif name == "anchor":
            parser.add_argument(flag, choices=("state", "history"), **extra)
        elif isinstance(value, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, **extra)
        else:
            parser.add_argument(flag, type=type(value), **extra)
    args = vars(parser.parse_args())
    compare, mine, output, use_wandb, algo = (args.pop(key) for key in ("compare", "use_my_exercises", "output", "wandb", "algo"))
    algos = ALGOS if compare else (algo,)
    tag = "compare" if compare else algo
    output = output or Path(__file__).resolve().parents[1] / "runs" / "llm_rl" / f"{tag}_{datetime.now():%Y%m%d_%H%M%S}"
    if mine:
        load_components(True)            # 先检查练习是否完成，再建输出目录
    output.mkdir(parents=True, exist_ok=False)
    task = DigitSumTask()
    histories, samples = {}, []
    for algo in algos:
        config = make_config(algo, **args)
        on_step, finish = wandb_logger(f"{algo}-seed{config.seed}", asdict(config)) if use_wandb else (None, None)
        policy, reference, history = train(config, mine, task=task, on_step=on_step)
        if finish:
            finish()
        histories[algo] = history
        write_history(output / f"{algo}_metrics.csv", history)
        (output / f"{algo}_config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
        if not samples:
            samples.append("== 训练前（参考策略）的采样 ==\n" + sample_text(task, reference, np.random.default_rng(7)))
        samples.append(f"== {algo} 训练后的采样 ==\n" + sample_text(task, policy, np.random.default_rng(7)))
    (output / "samples.txt").write_text("\n\n".join(samples), encoding="utf-8")
    shown = asdict(config)
    plot(histories, output / "compare.png", f"DigitSum RLVR: G={shown['group_size']}, kl_coef={shown['kl_coef']}, "
                                            f"agg={shown['agg_mode']}")
    plot_losses(histories, output / "loss_components.png")
    print("\n最终结果（最后 10 步平均）：")
    print(f"  {'algo':10s} {'reward':>7s} {'greedy':>7s} {'KL':>7s} {'len':>5s}")
    for algo, history in histories.items():
        tail = [r for r in history if "reward" in r][-10:]
        print(f"  {algo:10s} {np.mean([r['reward'] for r in tail]):7.3f} {history[-1]['greedy_acc']:7.3f} "
              f"{np.mean([r['kl'] for r in tail]):7.4f} {np.mean([r['resp_len'] for r in tail]):5.2f}")
    print(f"\n输出：{output}（compare.png、loss_components.png、samples.txt、*_metrics.csv）")


def plot_losses(histories, path):
    """每种算法一行：采样正确率 + actor 损失的各项（pg / KL / 熵）+ PPO 的 critic 损失。"""
    from ..visualize import LLM_LOSS_PANELS, plot_loss_rows
    rows = []
    for algo, history in histories.items():
        records = [record for record in history if "reward" in record]
        rows.append({"name": algo, "xlabel": "训练步", "updates": records, "panels": LLM_LOSS_PANELS, "config": {},
                     "episodes": [(record["step"], record["reward"]) for record in records],
                     "return_title": "采样正确率（最近 {window} 步平均）"})
    return plot_loss_rows(rows, path, title="llm_rl：每种算法的损失由哪些部分组成")


if __name__ == "__main__":
    main()
