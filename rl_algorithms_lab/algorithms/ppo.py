"""PPO-Clip：独立 actor/critic、GAE、多轮 minibatch 更新。"""
import numpy as np
import torch
from torch.distributions import Categorical, kl_divergence
from torch.nn import functional as F

from ..models import make_model


def compute_gae(rewards, values, next_values, terminated, truncated, gamma=.99, gae_lambda=.95):
    advantages = np.zeros_like(rewards, dtype=np.float32)
    last = 0.
    for i in reversed(range(len(rewards))):
        delta = rewards[i] + gamma * (not terminated[i]) * next_values[i] - values[i]
        # 截断时 delta 仍 bootstrap，但不串入 reset 后的新回合。
        last = delta + gamma * gae_lambda * (not (terminated[i] or truncated[i])) * last
        advantages[i] = last
    return advantages, advantages + values


def clipped_policy_loss(log_probs, old_log_probs, advantages, clip_ratio):
    ratio = (log_probs - old_log_probs).exp()
    return -torch.minimum(ratio * advantages,
                          ratio.clamp(1-clip_ratio, 1+clip_ratio) * advantages).mean()


def train(env, config, recorder):
    model = make_model(config).to(config.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, eps=1e-5)
    rng = np.random.default_rng(config.seed)
    observation, _ = env.reset(seed=config.seed)
    steps = 0
    while steps < config.steps:
        data = {key: [] for key in ("obs", "actions", "rewards", "values", "next_values",
                                    "terminated", "truncated", "log_probs")}
        for _ in range(min(config.rollout_steps, config.steps - steps)):
            with torch.no_grad():
                obs_tensor = torch.as_tensor(observation, device=config.device)
                distribution = model.distribution(obs_tensor)
                action = distribution.sample()
                value = float(model.value(obs_tensor))
                log_prob = float(distribution.log_prob(action))
            next_obs, reward, terminated, truncated, _ = env.step(int(action))
            with torch.no_grad():
                next_value = float(model.value(torch.as_tensor(next_obs, device=config.device)))
            row = (observation.copy(), int(action), reward, value, next_value,
                   terminated, truncated, log_prob)
            for key, item in zip(data, row):
                data[key].append(item)
            recorder.transition(observation, int(action), reward, next_obs, terminated, truncated)
            steps += 1
            observation = next_obs
            if terminated or truncated:
                observation, _ = env.reset()
        arrays = {key: np.asarray(value) for key, value in data.items()}
        advantages, returns = compute_gae(arrays["rewards"], arrays["values"], arrays["next_values"],
                                          arrays["terminated"], arrays["truncated"],
                                          config.gamma, config.gae_lambda)
        advantages = (advantages - advantages.mean()) / max(float(advantages.std()), 1e-8)
        tensors = {key: torch.as_tensor(value, device=config.device,
                   dtype=torch.long if key == "actions" else torch.float32)
                   for key, value in arrays.items()}
        advantages = torch.as_tensor(advantages, device=config.device)
        returns = torch.as_tensor(returns, dtype=torch.float32, device=config.device)
        with torch.no_grad():   # 只用于监控：更新前的策略，更新后与它比较真实 KL（与 TRPO 的约束量相同）
            old_policy = Categorical(logits=model.actor(tensors["obs"]))
        losses, kls, entropies, policy_losses, value_losses, clip_fracs = [], [], [], [], [], []
        for _ in range(config.update_epochs):
            indices = rng.permutation(len(returns))
            for start in range(0, len(indices), config.batch_size):
                batch = torch.as_tensor(indices[start:start+config.batch_size], device=config.device)
                distribution = model.distribution(tensors["obs"][batch])
                log_probs = distribution.log_prob(tensors["actions"][batch])
                policy_loss = clipped_policy_loss(log_probs, tensors["log_probs"][batch],
                                                 advantages[batch], config.clip_ratio)
                value_loss = F.mse_loss(model.value(tensors["obs"][batch]), returns[batch])
                entropy = distribution.entropy().mean()
                loss = policy_loss + .5 * value_loss - config.entropy_coef * entropy
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), .5)
                optimizer.step()
                with torch.no_grad():
                    log_ratio = log_probs - tensors["log_probs"][batch]
                    kls.append(float(((log_ratio.exp()-1) - log_ratio).mean()))
                    ratio, adv = log_ratio.exp(), advantages[batch]
                    # 被裁剪、梯度为 0 的样本比例（与 exercises E6.3 的条件相同）
                    clipped = ((adv > 0) & (ratio > 1 + config.clip_ratio)) | ((adv < 0) & (ratio < 1 - config.clip_ratio))
                    clip_fracs.append(float(clipped.float().mean()))
                losses.append(float(loss.detach()))
                entropies.append(float(entropy.detach()))
                policy_losses.append(float(policy_loss.detach()))
                value_losses.append(float(value_loss.detach()))
        with torch.no_grad():
            kl = float(kl_divergence(old_policy, model.distribution(tensors["obs"])).mean())
        # 总损失 loss = policy_loss + 0.5·value_loss − entropy_coef·entropy（各项都是本轮所有 minibatch 的平均）。
        # approx_kl：各 minibatch 更新前的 k3 估计的平均；kl：整轮更新结束后整批状态上的精确 KL(π_old‖π_new)。
        recorder.update(steps, loss=float(np.mean(losses)), approx_kl=float(np.mean(kls)),
                        entropy=float(np.mean(entropies)), kl=kl, policy_loss=float(np.mean(policy_losses)),
                        value_loss=float(np.mean(value_losses)), clip_frac=float(np.mean(clip_fracs)))
    return model
