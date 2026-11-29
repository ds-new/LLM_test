import numpy as np

from .algorithms.dp import action_values, evaluate_policy, policy_iteration, value_iteration
from .algorithms.mc import first_visit_update
from .algorithms.td import td_update
from .algorithms.sarsa import sarsa_update
from .algorithms.q_learning import q_learning_update


def epsilon_greedy(q_values, epsilon, rng):
    if rng.random() < epsilon:
        return int(rng.integers(len(q_values)))
    # 并列最优时随机打破平局，避免 argmax 永远偏向编号小的动作。
    best = np.flatnonzero(q_values == q_values.max())
    return int(rng.choice(best))


def train(env, model, config, recorder):
    n_states, n_actions = env.observation_space.n, env.action_space.n
    if config.algorithm == "dp":
        solver = value_iteration if config.dp_method == "value-iteration" else policy_iteration
        values, actions, residuals = solver(model, n_states, n_actions, config.gamma)
        for iteration, residual in enumerate(residuals, 1):
            recorder.update(iteration, bellman_residual=residual)
        return {"values": values, "q": action_values(model, values, n_actions, config.gamma),
                "policy": np.eye(n_actions)[actions]}
    rng = np.random.default_rng(config.seed)
    q = np.zeros((n_states, n_actions))
    counts = np.zeros_like(q, dtype=np.int64)
    values = np.zeros(n_states)
    random_policy = np.full_like(q, 1 / n_actions)
    exact_values = evaluate_policy(model, random_policy, config.gamma) if config.algorithm == "td" else None
    # 每个记录窗口内"损失"各组成部分的累计：loss = ½(目标 − 估计)²，TD 类的目标 = r + bootstrap。只读，不影响更新。
    window = {}

    def accumulate(estimate, target, reward=None):
        parts = {"loss": .5 * (target - estimate) ** 2, "estimate": estimate, "target": target}
        if reward is not None:
            parts.update(target_reward=reward, target_bootstrap=target - reward)
        for key, value in parts.items():
            total, count = window.get(key, (0., 0))
            window[key] = (total + float(value), count + 1)

    state, _ = env.reset(seed=config.seed)
    for episode in range(config.episodes):
        epsilon = config.epsilon_end + (config.epsilon_start - config.epsilon_end) * max(
            0., 1 - episode / max(1, config.episodes * .8))
        action = epsilon_greedy(q[state], epsilon, rng)
        trajectory = []
        while True:
            if config.algorithm == "td":
                action = int(rng.integers(n_actions))
            next_state, reward, terminated, truncated, _ = env.step(action)
            recorder.transition(state, action, reward, next_state, terminated, truncated)
            trajectory.append((state, action, reward))
            next_action = epsilon_greedy(q[next_state], epsilon, rng)
            if config.algorithm == "td":
                estimate = values[state]
                target = td_update(values, state, reward, next_state, terminated, config.alpha, config.gamma)
                accumulate(estimate, target, reward)
            elif config.algorithm == "sarsa":
                estimate = q[state, action]
                target = sarsa_update(q, state, action, reward, next_state, next_action, terminated,
                                      config.alpha, config.gamma)
                accumulate(estimate, target, reward)
            elif config.algorithm == "q-learning":
                estimate = q[state, action]
                target = q_learning_update(q, state, action, reward, next_state, terminated,
                                           config.alpha, config.gamma)
                accumulate(estimate, target, reward)
            state, action = next_state, next_action
            if terminated or truncated:
                if config.algorithm == "mc":
                    if truncated and not terminated:
                        raise RuntimeError("MC needs complete episodes; episode exceeded 10000 steps")
                    for target, estimate in first_visit_update(q, counts, trajectory, config.gamma):
                        accumulate(estimate, target)
                break
        if (episode + 1) % max(1, config.episodes // 100) == 0 and window:
            metrics = {key: total / count for key, (total, count) in window.items()}
            if exact_values is not None:
                metrics["value_rmse"] = float(np.sqrt(np.mean((values - exact_values) ** 2)))
            if config.algorithm != "td":
                metrics["epsilon"] = epsilon
            recorder.update(recorder.steps, **metrics)
            window.clear()
        state, _ = env.reset()
    if config.algorithm == "td":
        return {"values": values, "exact_values": exact_values, "policy": random_policy}
    return {"q": q, "values": q.max(1), "policy": np.eye(n_actions)[q.argmax(1)], "counts": counts}
