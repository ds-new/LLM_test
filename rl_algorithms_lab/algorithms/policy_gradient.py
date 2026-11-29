"""REINFORCE：完整回合的 reward-to-go，无 critic、无经验回放；可选 batch 平均 baseline。"""
import numpy as np
import torch
from torch.distributions import Categorical

from ..models import make_model


def discounted_returns(rewards, gamma):
    result = np.zeros(len(rewards), np.float32)
    total = 0.
    for i in reversed(range(len(rewards))):
        total = rewards[i] + gamma * total
        result[i] = total
    return result


def train(env, config, recorder):
    model = make_model(config).to(config.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    observation, _ = env.reset(seed=config.seed)
    steps = 0
    while steps < config.steps:
        batch_obs, batch_actions, batch_returns, batch_weights = [], [], [], []
        episodes = 0
        for _ in range(config.pg_batch_episodes):
            rewards = []
            while True:
                with torch.no_grad():
                    logits = model(torch.as_tensor(observation, device=config.device))
                    action = int(Categorical(logits=logits).sample())
                next_obs, reward, terminated, truncated, _ = env.step(action)
                recorder.transition(observation, action, reward, next_obs, terminated, truncated)
                batch_obs.append(observation.copy())
                batch_actions.append(action)
                rewards.append(reward)
                steps += 1
                observation = next_obs
                if terminated or truncated:
                    break
            # 对 CartPole 的 500 步完整评测回合优化，无 value bootstrap。
            batch_returns.extend(discounted_returns(rewards, config.gamma))
            batch_weights.extend(config.gamma ** np.arange(len(rewards)))
            episodes += 1
            observation, _ = env.reset()
            if steps >= config.steps:
                break
        observations = torch.as_tensor(np.asarray(batch_obs), device=config.device)
        actions = torch.as_tensor(batch_actions, device=config.device)
        returns = torch.as_tensor(np.asarray(batch_returns), device=config.device)
        if config.pg_baseline == "mean":
            # 与动作无关的常数 baseline：期望梯度不变、方差下降（见 experiments/pg_baseline_variance.py）
            returns = returns - returns.mean()
        weights = torch.as_tensor(np.asarray(batch_weights), dtype=torch.float32, device=config.device)
        distribution = Categorical(logits=model(observations))
        log_probs = distribution.log_prob(actions)
        # 按回合平均，gamma**t 对应折扣起始状态目标的 likelihood-ratio 梯度。
        loss = -(log_probs * returns * weights).sum() / episodes
        optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        # 损失的组成：log π(a|s) 与权重 γᵗ(G−b) 逐样本相乘后求和；熵不在损失里，只作监控。
        recorder.update(steps, loss=float(loss.detach()), entropy=float(distribution.entropy().mean().detach()),
                        log_prob=float(log_probs.detach().mean()), return_weight=float((returns * weights).mean()),
                        grad_norm=float(grad_norm))
    return model
