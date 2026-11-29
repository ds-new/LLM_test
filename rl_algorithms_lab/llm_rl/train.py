"""LLM 风格的 RL 训练循环：REINFORCE / RLOO / GRPO / PPO 在同一个可验证奖励任务上对比。

    # 四种算法对比（几秒钟，输出曲线与样例回答）
    python -m rl_algorithms_lab.llm_rl.train --compare

    # 单独训练，并调整关键超参
    python -m rl_algorithms_lab.llm_rl.train --algo grpo --group-size 4 --kl-coef 0.05
    python -m rl_algorithms_lab.llm_rl.train --compare --agg-mode seq-mean-token-sum

    # 做完 exercises 阶段 6/7 后，用你自己写的 GRPO/RLOO 优势、GAE、KL 估计器训练
    python -m rl_algorithms_lab.llm_rl.train --compare --use-my-exercises

一次训练迭代（与 verl 的 PPO/GRPO trainer 结构一致）：
    1. rollout：对每个 prompt 采样 G 条回答，记下 old_log_prob           （actor_rollout_ref.rollout.n = G）
    2. ref：在参考策略下计算 ref_log_prob                                 （ref worker）
    3. reward：规则判定 0/1                                              （reward function / RLVR）
    4. advantage：REINFORCE / RLOO / GRPO（组内）或 GAE（token 级 critic）  （algorithm.adv_estimator）
    5. update：若干 epoch × mini-batch 的 PPO-clip 更新，KL 作为 loss 或作为 reward 惩罚
"""
import argparse
import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from . import losses
from .policy import Adam, TabularPolicy
from .task import DigitSumTask

ALGOS = ("reinforce", "rloo", "grpo", "ppo")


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

    def __post_init__(self):
        if self.algo not in ALGOS:
            raise ValueError(f"algo must be one of {ALGOS}")
        if self.group_size < 2 and self.algo in ("rloo", "grpo"):
            raise ValueError("group-based estimators need group_size >= 2")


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
    if config.algo in ("reinforce", "rloo", "grpo"):
        if config.algo == "reinforce":
            seq_adv = rewards.copy()
        else:
            groups = rewards.reshape(-1, G)
            seq_adv = np.concatenate([comp[config.algo](g) for g in groups])
            stats["zero_adv_groups"] = float(np.mean(groups.std(1) == 0))
        return seq_adv[:, None] * mask, None, stats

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


def subset(rollout, index):
    from .policy import Rollout
    return Rollout(rollout.prompt_ids[index], rollout.tokens[index], rollout.mask[index],
                   rollout.partial[index], rollout.logp[index])


def train(config, use_my_exercises=False, verbose=True, task=None):
    comp = load_components(use_my_exercises)
    task = task or DigitSumTask()
    rng = np.random.default_rng(config.seed)
    policy = TabularPolicy(task, seed=1234)          # 所有算法从同一个"预训练模型"出发
    reference = policy.copy()
    optimizer = Adam(policy.logits.shape, config.lr)
    critic = np.zeros(policy.logits.shape[:-1])
    critic_optimizer = Adam(critic.shape, config.critic_lr)
    all_prompts = np.arange(len(task.targets))
    history = []
    for step in range(config.steps + 1):
        # ---- 评估：每个 prompt 贪心解码一次（相当于 temperature=0 的 pass@1）
        greedy = policy.sample(all_prompts, rng, greedy=True)
        greedy_acc = float(task.reward(all_prompts, greedy.tokens, greedy.mask).mean())
        if step == config.steps:
            history.append({"step": step, "greedy_acc": greedy_acc})
            break
        # ---- 1. rollout
        prompt_ids = np.repeat(all_prompts, config.group_size)
        rollout = policy.sample(prompt_ids, rng, temperature=config.temperature)
        old_logp = rollout.logp if config.temperature == 1. else policy.log_probs(rollout)
        # ---- 2. 参考策略 log prob；3. 奖励
        ref_logp = reference.log_probs(rollout)
        correct = task.reward(prompt_ids, rollout.tokens, rollout.mask)
        rewards = correct + config.reward_shift
        # ---- 4. 优势
        adv, returns, adv_stats = compute_advantages(config, rollout, rewards, old_logp, ref_logp, critic, comp)
        # ---- 5. 多轮 mini-batch 更新
        B = len(prompt_ids)
        update_stats = []
        for _ in range(config.epochs):
            for index in np.array_split(rng.permutation(B), config.minibatches):
                mb = subset(rollout, index)
                kl_in_loss = 0. if config.algo == "ppo" else config.kl_coef
                loss, grad_logits, s = losses.actor_loss_and_grad(
                    policy.token_logits(mb), mb.tokens, mb.mask, old_logp[index], ref_logp[index], adv[index],
                    config.clip_ratio, kl_in_loss, config.kl_type, config.entropy_coef, config.agg_mode)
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
        mask = rollout.mask
        record = {
            "step": step, "greedy_acc": greedy_acc, "reward": float(correct.mean()),
            "kl": losses.exact_kl(policy.token_logits(rollout), reference.token_logits(rollout), mask),
            "entropy": losses.entropy_of(policy.token_logits(rollout), mask),
            "resp_len": float(rollout.lengths.mean()),
            "clip_frac": float(np.mean([s["clip_frac"] for s in update_stats])),
            "ratio_max": float(np.max([s["ratio_max"] for s in update_stats])),
            # 损失各项：本步所有 epoch × minibatch 的平均；actor_loss = pg_loss + kl_term + entropy_term
            **{key: float(np.mean([s[key] for s in update_stats]))
               for key in ("actor_loss", "pg_loss", "kl_term", "entropy_term", "critic_loss") if key in update_stats[0]},
            **adv_stats,
        }
        history.append(record)
        if verbose and (step % 25 == 0 or step == config.steps - 1):
            print(f"  [{config.algo}] step {step:3d}  reward {record['reward']:.3f}  greedy_acc {greedy_acc:.3f}  "
                  f"KL {record['kl']:.4f}  len {record['resp_len']:.2f}  clip {record['clip_frac']:.3f}", flush=True)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algo", choices=ALGOS, default="grpo")
    parser.add_argument("--compare", action="store_true", help="依次训练四种算法并画在一起")
    parser.add_argument("--use-my-exercises", action="store_true")
    parser.add_argument("--output", type=Path)
    defaults = LLMRLConfig()
    for name, value in asdict(defaults).items():
        if name == "algo":
            continue
        flag = "--" + name.replace("_", "-")
        if name == "agg_mode":
            parser.add_argument(flag, default=value,
                                choices=("token-mean", "seq-mean-token-mean", "seq-mean-token-sum"))
        elif name == "kl_type":
            parser.add_argument(flag, default=value, choices=("k1", "k2", "k3"))
        else:
            parser.add_argument(flag, type=type(value), default=value)
    args = vars(parser.parse_args())
    compare, mine, output = args.pop("compare"), args.pop("use_my_exercises"), args.pop("output")
    algos = ALGOS if compare else (args["algo"],)
    tag = "compare" if compare else args["algo"]
    output = output or Path(__file__).resolve().parents[1] / "runs" / "llm_rl" / f"{tag}_{datetime.now():%Y%m%d_%H%M%S}"
    if mine:
        load_components(True)            # 先检查练习是否完成，再建输出目录
    output.mkdir(parents=True, exist_ok=False)
    task = DigitSumTask()
    histories, samples = {}, []
    for algo in algos:
        config = LLMRLConfig(**{**args, "algo": algo})
        policy, reference, history = train(config, mine, task=task)
        histories[algo] = history
        write_history(output / f"{algo}_metrics.csv", history)
        (output / f"{algo}_config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
        if not samples:
            samples.append("== 训练前（参考策略）的采样 ==\n" + sample_text(task, reference, np.random.default_rng(7)))
        samples.append(f"== {algo} 训练后的采样 ==\n" + sample_text(task, policy, np.random.default_rng(7)))
    (output / "samples.txt").write_text("\n\n".join(samples), encoding="utf-8")
    plot(histories, output / "compare.png", f"DigitSum RLVR: G={args['group_size']}, kl_coef={args['kl_coef']}, "
                                            f"agg={args['agg_mode']}")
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
