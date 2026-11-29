"""Bug Hunt · 第 1 轮 · Case 1：PPO（CartPole）

这是一个完整的 PPO 实现，**恰好有 1 个 bug**。环境、网络、优化器与几个数学小函数从
experiments/trpo_vs_ppo.py 导入，它们是可信的；bug 只在本文件里。

按这个顺序做（规则见 bug_hunt/README.md）：
1. 先只看症状图 bug_hunt/symptoms/case1.png，写下诊断：哪个环节坏了、为什么会产生这些症状。
2. 再读本文件，找到那一行，修好它。可以随意加打印、改超参数做实验来验证你的假设。
3. 运行检查（只告诉你修好没有，不给提示）：
       python -m rl_algorithms_lab.bug_hunt check 1
   想看修好后的曲线：
       python -m rl_algorithms_lab.bug_hunt symptoms 1
"""
import numpy as np

from ..experiments.trpo_vs_ppo import CartPole, MLP, Adam, categorical_kl, clip_by_global_norm, log_softmax, softmax

GAMMA = .99             # 折扣因子
GAE_LAMBDA = .95
LR = 3e-4               # actor 与 critic 共用的 Adam 学习率
ROLLOUT_STEPS = 1024    # 每批数据的环境步数
MINIBATCH = 64
EPOCHS = 10             # 每批数据重复使用的轮数
CLIP = .2
ENTROPY_COEF = .01
VALUE_COEF = .5
MAX_GRAD_NORM = .5
TOTAL_STEPS = 100000


def make_agent(seed):
    """策略网络、价值网络和各自的 Adam；初始化与工程中的 PPO 相同（正交初始化，策略输出层 gain=0.01）。"""
    rng = np.random.default_rng(seed)
    actor = MLP((4, 64, 64, 2), .01, rng)
    critic = MLP((4, 64, 64, 1), 1., rng)
    return rng, actor, critic, Adam(actor.theta.size, LR), Adam(critic.theta.size, LR)


def collect_rollout(env, actor, critic, obs, episode_return, rng, n_steps=ROLLOUT_STEPS):
    """用当前策略与环境交互 n_steps 步，回合结束后自动 reset。

    batch 中每个数组的第一维是时间步：
        obs, actions        当时的观测与采样到的动作
        logp                采样时策略给这个动作的 log 概率 log π_old(a|s)
        rewards, next_obs   这一步的奖励与之后的观测（回合结束时是结束那一刻的观测，而不是 reset 后的）
        terminated          回合真正结束（杆倒了或车出界），之后不再有任何奖励
        truncated           回合被时间上限（500 步）截断，如果继续本来还会有奖励
        values, next_values critic 对 obs、next_obs 的估值 V(s)、V(s')
    返回 (batch, 下一批的起始观测, 当前未结束回合的累计回报, 本批结束的回合 [(批内步数, 回报)])。
    """
    keys = ("obs", "actions", "logp", "rewards", "next_obs", "terminated", "truncated")
    rows = {key: [] for key in keys}
    finished = []
    for t in range(n_steps):
        logits = actor.forward(obs[None])[0][0]
        action = int((softmax(logits).cumsum() > rng.random()).argmax())
        next_obs, reward, terminated, truncated = env.step(action)
        for key, item in zip(keys, (obs, action, log_softmax(logits)[action], reward, next_obs, terminated, truncated)):
            rows[key].append(item)
        episode_return += reward
        obs = next_obs
        if terminated or truncated:
            finished.append((t + 1, episode_return))
            obs, episode_return = env.reset(), 0.
    batch = {key: np.asarray(value) for key, value in rows.items()}
    batch["values"] = critic.forward(batch["obs"])[0][:, 0]
    batch["next_values"] = critic.forward(batch["next_obs"])[0][:, 0]
    return batch, obs, episode_return, finished


def compute_gae(batch, gamma=GAMMA, lam=GAE_LAMBDA):
    """广义优势估计（GAE）。返回未标准化的优势 A_t。"""
    rewards, values, next_values = batch["rewards"], batch["values"], batch["next_values"]
    terminated, truncated = batch["terminated"], batch["truncated"]
    advantages, last = np.zeros(len(rewards)), 0.
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * (1. - terminated[t]) * next_values[t] - values[t]
        last = delta + gamma * lam * (1. - (terminated[t] or truncated[t])) * last
        advantages[t] = last
    return advantages


def ppo_update(actor, critic, opt_actor, opt_critic, batch, rng):
    """在同一批数据上做 EPOCHS 轮 minibatch 更新。

    损失 = 策略项 −mean(min(ρ·A, clip(ρ, 1−ε, 1+ε)·A)) + VALUE_COEF·mean((V − R)²) − ENTROPY_COEF·熵，
    ρ = π(a|s) / π_old(a|s)。网络没有自动求导，梯度按公式直接写出（推导见 exercises 的 E6.3）。
    返回各 minibatch 统计量的平均，以及整批更新前后策略之间的精确 KL。
    """
    obs, actions = batch["obs"], batch["actions"]
    adv, targets = batch["adv"], batch["targets"]
    n, eye = len(actions), np.eye(2)
    logp_before = log_softmax(actor.forward(obs)[0])
    log = {key: [] for key in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac", "grad_norm")}
    for _ in range(EPOCHS):
        index = rng.permutation(n)
        for start in range(0, n, MINIBATCH):
            b = index[start:start + MINIBATCH]
            m, rows = len(b), np.arange(len(b))
            logp_old = log_softmax(actor.forward(obs[b])[0])[rows, actions[b]]
            logits, cache_a = actor.forward(obs[b])
            lsm = log_softmax(logits)
            p = np.exp(lsm)
            log_ratio = lsm[rows, actions[b]] - logp_old
            ratio = np.exp(log_ratio)
            a = adv[b]
            clipped = ((a > 0) & (ratio > 1 + CLIP)) | ((a < 0) & (ratio < 1 - CLIP))
            d_logp = np.where(clipped, 0., -ratio * a) / m
            entropy = -(p * lsm).sum(1, keepdims=True)
            d_logits = d_logp[:, None] * (eye[actions[b]] - p) + ENTROPY_COEF * p * (lsm + entropy) / m
            v, cache_c = critic.forward(obs[b])
            d_v = VALUE_COEF * 2 * (v - targets[b, None]) / m
            grads = [actor.vjp(cache_a, d_logits), critic.vjp(cache_c, d_v)]
            grad_norm = np.sqrt(sum(float(g @ g) for g in grads))
            g_actor, g_critic = clip_by_global_norm(grads, MAX_GRAD_NORM)
            opt_actor.step(actor.theta, g_actor)
            opt_critic.step(critic.theta, g_critic)
            surrogate = np.minimum(ratio * a, np.clip(ratio, 1 - CLIP, 1 + CLIP) * a)
            for key, value in (("policy_loss", -surrogate.mean()), ("value_loss", ((v[:, 0] - targets[b]) ** 2).mean()),
                               ("entropy", entropy.mean()), ("approx_kl", ((ratio - 1) - log_ratio).mean()),
                               ("clip_frac", clipped.mean()), ("grad_norm", grad_norm)):
                log[key].append(float(value))
    stats = {key: float(np.mean(values)) for key, values in log.items()}
    stats["kl"] = float(categorical_kl(logp_before, log_softmax(actor.forward(obs)[0])).mean())
    return stats


def train_step(env, agent, obs, episode_return):
    """采一批数据 → 计算优势与价值目标 → 更新一次。返回 (统计量, 下一批起始观测, 未结束回合的回报, 结束的回合)。"""
    rng, actor, critic, opt_actor, opt_critic = agent
    batch, obs, episode_return, finished = collect_rollout(env, actor, critic, obs, episode_return, rng)
    adv = compute_gae(batch)
    batch["targets"] = adv + batch["values"]
    batch["adv"] = (adv - adv.mean()) / max(float(adv.std()), 1e-8)
    stats = ppo_update(actor, critic, opt_actor, opt_critic, batch, rng)
    var_targets = float(batch["targets"].var())
    stats.update(explained_var=1 - float((batch["targets"] - batch["values"]).var()) / max(var_targets, 1e-8),
                 value_mean=float(batch["values"].mean()), target_mean=float(batch["targets"].mean()),
                 adv_std=float(adv.std()))
    return stats, obs, episode_return, finished


def train(seed, total_steps=TOTAL_STEPS):
    """完整训练。返回 {"updates": 每次更新的统计量, "episodes": [(结束时的环境步数, 回报)]}。"""
    agent = make_agent(seed)
    env = CartPole(seed)
    obs, episode_return, steps = env.reset(), 0., 0
    updates, episodes = [], []
    while steps < total_steps:
        start = steps
        stats, obs, episode_return, finished = train_step(env, agent, obs, episode_return)
        steps += ROLLOUT_STEPS
        stats["step"] = steps
        updates.append(stats)
        episodes += [(start + t, value) for t, value in finished]
    return {"updates": updates, "episodes": episodes}
