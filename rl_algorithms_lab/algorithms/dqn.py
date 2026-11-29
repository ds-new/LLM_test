"""DQN：环形经验回放、独立目标网络、Huber loss、ε-greedy；可选 Double DQN 目标。"""
from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from ..models import make_model


class ReplayBuffer:
    def __init__(self, capacity, observation_shape, seed=0):
        self.capacity, self.position, self.size = capacity, 0, 0
        self.rng = np.random.default_rng(seed)
        self.observations = np.empty((capacity, *observation_shape), np.float32)
        self.next_observations = np.empty_like(self.observations)
        self.actions = np.empty(capacity, np.int64)
        self.rewards = np.empty(capacity, np.float32)
        self.terminated = np.empty(capacity, bool)

    def __len__(self):
        return self.size

    def add(self, observation, action, reward, next_observation, terminated):
        i = self.position
        self.observations[i], self.next_observations[i] = observation, next_observation
        self.actions[i], self.rewards[i], self.terminated[i] = action, reward, terminated
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        if batch_size > self.size:
            raise ValueError("not enough transitions in replay")
        indices = self.rng.choice(self.size, batch_size, replace=False)
        return tuple(torch.from_numpy(array[indices]) for array in (
            self.observations, self.actions, self.rewards, self.next_observations,
            self.terminated))


@torch.no_grad()
def dqn_targets(rewards, terminated, next_values, gamma):
    # 时间上限 truncated 不会屏蔽 bootstrap；真正 terminated 才会。
    return rewards + gamma * (~terminated).float() * next_values


def train(env, config, recorder):
    model = make_model(config).to(config.device)
    target = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    replay = ReplayBuffer(config.buffer_size, env.observation_space.shape, config.seed)
    rng = np.random.default_rng(config.seed)
    observation, _ = env.reset(seed=config.seed)
    updates = 0
    for step in range(1, config.steps + 1):
        fraction = min(1., (step - 1) / max(1, config.steps * .5))
        epsilon = config.epsilon_start + fraction * (config.epsilon_end-config.epsilon_start)
        if rng.random() < epsilon:
            action = int(rng.integers(env.action_space.n))
        else:
            with torch.no_grad():
                action = int(model(torch.as_tensor(observation, device=config.device)).argmax())
        next_observation, reward, terminated, truncated, _ = env.step(action)
        replay.add(observation, action, reward, next_observation, terminated)
        recorder.transition(observation, action, reward, next_observation, terminated, truncated)
        if step >= config.warmup and len(replay) >= config.batch_size and step % config.train_frequency == 0:
            obs, actions, rewards, next_obs, terminals = (
                item.to(config.device) for item in replay.sample(config.batch_size))
            with torch.no_grad():
                next_q = target(next_obs)
                if config.double_dqn:   # 在线网络选 a*，目标网络估值，减小 max 的过估计
                    best = model(next_obs).argmax(1, keepdim=True)
                    next_values = next_q.gather(1, best).squeeze(1)
                else:
                    next_values = next_q.max(1).values
            targets = dqn_targets(rewards, terminals, next_values, config.gamma)
            q_values = model(obs).gather(1, actions[:, None]).squeeze(1)
            loss = F.smooth_l1_loss(q_values, targets)
            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
            optimizer.step()
            updates += 1
            if updates % config.target_interval == 0:
                target.load_state_dict(model.state_dict())
            # 损失的组成（更新前的数值）：Huber(Q(s,a) − y)，y = r + γ(1−terminated)·max Q_target(s')
            error = (q_values.detach() - targets).abs()
            recorder.update(step, loss=float(loss.detach()), epsilon=epsilon,
                            estimate=float(q_values.detach().mean()), target=float(targets.mean()),
                            target_reward=float(rewards.mean()), target_bootstrap=float((targets - rewards).mean()),
                            td_abs=float(error.mean()), huber_linear_frac=float((error > 1).float().mean()),
                            grad_norm=float(grad_norm))
        observation = next_observation
        if terminated or truncated:
            observation, _ = env.reset()
    return model
