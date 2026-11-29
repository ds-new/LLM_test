"""实验 7：损失解剖——每种算法的损失由哪几部分组成，各部分在训练中怎么变。

    python -m rl_algorithms_lab.experiments.loss_anatomy               # 20–40 秒，生成三张图
    python -m rl_algorithms_lab.experiments.loss_anatomy --seed 1

只依赖 numpy + matplotlib，三张图都是"每行一个算法：第一列训练回报，其后每列损失的一个组成部分"：
  1. loss_anatomy_tabular.png：DP / MC / TD(0) / SARSA / Q-learning（FrozenLake 4×4，不打滑）。
     直接调用 tabular_train.train——与 train.py 用同一份代码；环境换成与 gymnasium 逐位一致的 numpy 版。
  2. loss_anatomy_cartpole.png：DQN / REINFORCE / PPO / TRPO（CartPole）。numpy 版，网络结构、初始化方式、
     超参以及记录的列名都与 algorithms/ 下的 torch 版一致。
  3. loss_anatomy_llm.png：llm_rl 中的 REINFORCE / RLOO / GRPO / PPO，直接调用 llm_rl.train.train。
torch 版真实训练后，同样的图在每个运行目录的 loss_components.png，以及
    python -m rl_algorithms_lab.visualize --suite <benchmark 输出目录>   →   compare_loss_components.png

先预测再看：哪些"损失"会随着训练变大？为什么一个变大的损失并不代表学坏了？
"""
import argparse
import time
from types import SimpleNamespace

import numpy as np

from ._common import OUTPUT
from .trpo_vs_ppo import MLP, Adam, CartPole, Settings, clip_by_global_norm, log_softmax, softmax
from .trpo_vs_ppo import run as run_actor_critic
from ..config import Config
from ..data import Recorder
from ..llm_rl.train import ALGOS as LLM_ALGOS, LLMRLConfig, train as train_llm
from ..tabular_train import train as train_tabular
from ..visualize import LLM_LOSS_PANELS, LOSS_PANELS, plot_loss_rows


# ---------------------------------------------------------------- 表格算法：numpy 版 FrozenLake + 真实的 tabular_train

class FrozenLake:
    """gymnasium FrozenLake-v1（map_name="4x4"、is_slippery=False）加 TimeLimit 的 numpy 版。"""
    MAP = ("SFFF", "FHFH", "FFFH", "HFFG")
    MOVES = ((0, -1), (1, 0), (0, 1), (-1, 0))          # 动作 0 左、1 下、2 右、3 上

    def __init__(self, max_steps=100):
        self.observation_space, self.action_space = SimpleNamespace(n=16), SimpleNamespace(n=4)
        self.max_steps = max_steps

    def transition(self, state, action):
        row, col = divmod(state, 4)
        if self.MAP[row][col] in "GH":                  # 终止状态在模型里是吸收的（gymnasium 的 P 也是这样）
            return state, 0., True
        d_row, d_col = self.MOVES[action]
        row, col = min(max(row + d_row, 0), 3), min(max(col + d_col, 0), 3)
        tile = self.MAP[row][col]
        return row * 4 + col, float(tile == "G"), tile in "GH"

    def model(self):
        """与 envs.export_mdp → load_mdp 得到的结构相同：model[s][a] = [(概率, s', r, terminated)]。"""
        return {s: {a: [(1., *self.transition(s, a))] for a in range(4)} for s in range(16)}

    def reset(self, seed=None):
        self.state, self.t = 0, 0
        return 0, {}

    def step(self, action):
        self.state, reward, terminated = self.transition(self.state, action)
        self.t += 1
        return self.state, reward, terminated, self.t >= self.max_steps, {}


def run_tabular(algorithm, seed, episodes):
    config = Config(algorithm=algorithm, seed=seed, episodes=episodes)
    env = FrozenLake(10000 if algorithm == "mc" else 100)      # 与 envs.make_env 相同：MC 训练放宽到 10000 步
    recorder = Recorder()
    train_tabular(env, env.model(), config, recorder)
    return {"updates": recorder.updates, "episodes": [(row["step"], row["return"]) for row in recorder.episodes],
            "config": vars(config)}


# ---------------------------------------------------------------- CartPole：numpy 版 DQN 与 REINFORCE（PPO / TRPO 来自实验 6）

def dqn_loss_and_grad(net, obs, actions, targets):
    """smooth_l1(Q(s,a), y)（β=1，batch 平均）及其对参数的梯度；y 视为常数。返回 (loss, grad, Q(s,a))。"""
    rows = np.arange(len(actions))
    q_all, cache = net.forward(obs)
    q = q_all[rows, actions]
    error = q - targets
    loss = float(np.where(abs(error) < 1, .5 * error ** 2, abs(error) - .5).mean())
    d_out = np.zeros_like(q_all)
    d_out[rows, actions] = np.clip(error, -1, 1) / len(actions)        # Huber 的导数：|δ|>1 时饱和为 ±1
    return loss, net.vjp(cache, d_out), q


def reinforce_loss_and_grad(net, obs, actions, weights, n_episodes):
    """−Σ log π(a|s)·w / 回合数，w = γᵗ(G−b)。返回 (loss, grad, log π(a|s), 各状态的 log 概率)。"""
    logits, cache = net.forward(obs)
    lsm = log_softmax(logits)
    log_probs = lsm[np.arange(len(actions)), actions]
    loss = -float((log_probs * weights).sum()) / n_episodes
    d_logits = -(np.eye(logits.shape[1])[actions] - np.exp(lsm)) * weights[:, None] / n_episodes   # E5.2
    return loss, net.vjp(cache, d_logits), log_probs, lsm


def run_dqn(seed, steps=60000, lr=1e-3, hidden=64, buffer_size=50000, warmup=1000, train_frequency=4,
            target_interval=250, batch_size=64, gamma=.99, epsilon_start=1., epsilon_end=.05):
    """与 algorithms/dqn.py 相同：ReLU 网络 + PyTorch 默认初始化、环形回放、目标网络、Huber 损失、梯度范数上限 10。"""
    rng, replay_rng = np.random.default_rng(seed), np.random.default_rng(seed)
    env, net = CartPole(seed), MLP((4, hidden, hidden, 2), rng=np.random.default_rng(seed + 10_000),
                                   activation="relu", init="torch")
    target_theta, optimizer = net.theta.copy(), Adam(net.theta.size, lr, eps=1e-8)
    buffer = {"obs": np.empty((buffer_size, 4)), "next_obs": np.empty((buffer_size, 4)),
              "action": np.empty(buffer_size, int), "reward": np.empty(buffer_size), "terminated": np.empty(buffer_size, bool)}
    position = size = updates = 0
    episodes, records, episode_return = [], [], 0.
    obs = env.reset()
    for step in range(1, steps + 1):
        epsilon = epsilon_start + min(1., (step - 1) / max(1, steps * .5)) * (epsilon_end - epsilon_start)
        action = int(rng.integers(2)) if rng.random() < epsilon else int(net.forward(obs[None])[0][0].argmax())
        next_obs, reward, terminated, truncated = env.step(action)
        for key, value in (("obs", obs), ("next_obs", next_obs), ("action", action), ("reward", reward),
                           ("terminated", terminated)):
            buffer[key][position] = value
        position, size = (position + 1) % buffer_size, min(size + 1, buffer_size)
        if step >= warmup and size >= batch_size and step % train_frequency == 0:
            index = replay_rng.choice(size, batch_size, replace=False)
            rewards = buffer["reward"][index]
            next_values = net.forward(buffer["next_obs"][index], target_theta)[0].max(1)
            targets = rewards + gamma * ~buffer["terminated"][index] * next_values      # y，不回传梯度
            loss, grad, q = dqn_loss_and_grad(net, buffer["obs"][index], buffer["action"][index], targets)
            optimizer.step(net.theta, clip_by_global_norm([grad], 10.)[0])
            updates += 1
            if updates % target_interval == 0:
                target_theta = net.theta.copy()
            error = abs(q - targets)
            records.append({"step": step, "loss": loss, "epsilon": epsilon, "estimate": float(q.mean()),
                            "target": float(targets.mean()), "target_reward": float(rewards.mean()),
                            "target_bootstrap": float((targets - rewards).mean()), "td_abs": float(error.mean()),
                            "huber_linear_frac": float((error > 1).mean()), "grad_norm": float(np.sqrt(grad @ grad))})
        episode_return += reward
        obs = next_obs
        if terminated or truncated:
            episodes.append((step, episode_return))
            obs, episode_return = env.reset(), 0.
    return {"updates": records, "episodes": episodes, "config": {}}


def run_reinforce(seed, steps=60000, lr=3e-3, hidden=64, batch_episodes=8, gamma=.99, baseline=False):
    """与 algorithms/policy_gradient.py 相同：完整回合 reward-to-go、乘 γᵗ、按回合数平均、梯度范数上限 1。"""
    rng = np.random.default_rng(seed)
    env, net = CartPole(seed), MLP((4, hidden, hidden, 2), rng=np.random.default_rng(seed + 10_000), init="torch")
    optimizer = Adam(net.theta.size, lr, eps=1e-8)
    episodes, records, done_steps = [], [], 0
    obs = env.reset()
    while done_steps < steps:
        batch_obs, batch_actions, batch_returns, batch_weights, n_episodes = [], [], [], [], 0
        for _ in range(batch_episodes):
            rewards = []
            while True:
                p = softmax(net.forward(obs[None])[0][0])
                action = int((p.cumsum() > rng.random()).argmax())
                next_obs, reward, terminated, truncated = env.step(action)
                batch_obs.append(obs)
                batch_actions.append(action)
                rewards.append(reward)
                done_steps += 1
                obs = next_obs
                if terminated or truncated:
                    break
            total, returns = 0., np.zeros(len(rewards))
            for t in reversed(range(len(rewards))):
                total = rewards[t] + gamma * total
                returns[t] = total
            batch_returns.extend(returns)
            batch_weights.extend(gamma ** np.arange(len(rewards)))
            n_episodes += 1
            episodes.append((done_steps, sum(rewards)))
            obs = env.reset()
            if done_steps >= steps:
                break
        returns, weights, actions = np.asarray(batch_returns), np.asarray(batch_weights), np.asarray(batch_actions)
        if baseline:
            returns = returns - returns.mean()
        loss, grad, log_probs, lsm = reinforce_loss_and_grad(net, np.asarray(batch_obs), actions, returns * weights,
                                                             n_episodes)
        optimizer.step(net.theta, clip_by_global_norm([grad], 1.)[0])
        records.append({"step": done_steps, "loss": loss, "entropy": float(-(np.exp(lsm) * lsm).sum(1).mean()),
                        "log_prob": float(log_probs.mean()), "return_weight": float((returns * weights).mean()),
                        "grad_norm": float(np.sqrt(grad @ grad))})
    return {"updates": records, "episodes": episodes, "config": {}}


def run_cartpole(algorithm, seed, steps):
    if algorithm == "dqn":
        return run_dqn(seed, steps)
    if algorithm == "policy-gradient":
        return run_reinforce(seed, steps)
    settings = Settings(algo=algorithm, steps=steps)
    result = run_actor_critic(settings, seed)
    return {"updates": result["updates"], "episodes": [tuple(e) for e in result["episodes"]],
            "config": {"entropy_coef": settings.entropy_coef, "max_kl": settings.max_kl}}


# ---------------------------------------------------------------- 汇总

def trend_lines(name, result, panels):
    """每个组成部分：训练前 10% 与后 10% 次更新的平均值，"开始 → 结束"。"""
    lines, updates = [], result["updates"]
    head, tail = updates[:max(1, len(updates) // 10)], updates[-max(1, len(updates) // 10):]
    for title, series, _ in panels:
        for key, label, coef in series:
            if not updates or key not in updates[0]:
                continue
            if isinstance(coef, str):
                coef = (-1. if coef.startswith("-") else 1.) * result["config"].get(coef.lstrip("-"), 0.)
            start, end = (coef * np.mean([row[key] for row in part if key in row]) for part in (head, tail))
            lines.append(f"    {label:<28s} {start:>10.4g} → {end:<10.4g}")
    return [f"  {name}"] + lines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=15000, help="表格算法的训练回合数（与 standard 预算相同）")
    parser.add_argument("--steps", type=int, default=60000, help="CartPole 算法的环境步数（与 standard 预算相同）")
    parser.add_argument("--llm-steps", type=int, default=200)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = ["各组成部分：训练前 10% → 后 10% 次更新的平均值"]

    parts = {
        "tabular": ([("dp", "DP（价值迭代）"), ("mc", "MC"), ("td", "TD(0)"), ("sarsa", "SARSA"), ("q-learning", "Q-learning")],
                    lambda algorithm: run_tabular(algorithm, args.seed, args.episodes)),
        "cartpole": ([("dqn", "DQN"), ("policy-gradient", "REINFORCE"), ("ppo", "PPO"), ("trpo", "TRPO")],
                     lambda algorithm: run_cartpole(algorithm, args.seed, args.steps)),
    }
    for part, (algorithms, runner) in parts.items():
        rows = []
        for algorithm, name in algorithms:
            started = time.perf_counter()
            result = runner(algorithm)
            print(f"  {name:12s} {len(result['updates']):6d} 条记录  {time.perf_counter() - started:5.1f}s", flush=True)
            report += trend_lines(name, result, LOSS_PANELS[algorithm])
            row = {"name": name, "updates": result["updates"], "episodes": result["episodes"],
                   "panels": LOSS_PANELS[algorithm], "config": result["config"],
                   "xlabel": "DP 迭代次数" if algorithm == "dp" else "环境步数",
                   "no_return_text": "DP 直接用转移模型，\n没有训练回合"}
            if algorithm == "td":
                row["return_title"] = "被评估的随机策略：成功率（最近 {window} 回合）"
            elif part == "tabular":
                row["return_title"] = "成功率（最近 {window} 回合平均）"
            rows.append(row)
        title = {"tabular": "表格算法（FrozenLake）：损失的各个组成部分",
                 "cartpole": "CartPole 上的神经网络算法：损失的各个组成部分"}[part]
        print(f"图已保存：{plot_loss_rows(rows, OUTPUT / f'loss_anatomy_{part}.png', title=title)}")

    rows = []
    for algo in LLM_ALGOS:
        started = time.perf_counter()
        _, _, history = train_llm(LLMRLConfig(algo=algo, steps=args.llm_steps, seed=args.seed), verbose=False)
        records = [record for record in history if "reward" in record]
        print(f"  {'llm ' + algo:12s} {len(records):6d} 条记录  {time.perf_counter() - started:5.1f}s", flush=True)
        report += trend_lines(f"llm_rl {algo}", {"updates": records, "config": {}}, LLM_LOSS_PANELS)
        rows.append({"name": algo, "xlabel": "训练步", "updates": records, "panels": LLM_LOSS_PANELS, "config": {},
                     "episodes": [(record["step"], record["reward"]) for record in records],
                     "return_title": "采样正确率（最近 {window} 步平均）"})
    print(f"图已保存：{plot_loss_rows(rows, OUTPUT / 'loss_anatomy_llm.png', title='llm_rl：损失的各个组成部分')}")
    print("\n" + "\n".join(report))


if __name__ == "__main__":
    main()
