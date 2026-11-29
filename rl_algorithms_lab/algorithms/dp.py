"""已知转移模型 P[s][a] 下的策略评估、价值迭代与策略迭代。"""

import numpy as np


def action_values(model, values, n_actions, gamma):
    q = np.zeros((len(values), n_actions), dtype=np.float64)
    for state in range(len(values)):
        for action in range(n_actions):
            for probability, next_state, reward, terminated in model[state][action]:
                q[state, action] += probability * (
                    reward + gamma * (not terminated) * values[next_state]
                )
    return q


def evaluate_policy(model, policy, gamma=.99, tolerance=1e-10, max_iterations=10000):
    """策略必须是 [状态, 动作] 的概率矩阵。"""
    if not 0 <= gamma < 1:
        raise ValueError("gamma must be in [0, 1)")
    policy = np.asarray(policy, dtype=np.float64)
    if policy.ndim != 2 or np.any(policy < 0) or not np.allclose(policy.sum(1), 1):
        raise ValueError("policy rows must be probability distributions")
    values = np.zeros(len(policy))
    for _ in range(max_iterations):
        updated = (policy * action_values(model, values, policy.shape[1], gamma)).sum(1)
        if np.max(np.abs(updated - values)) < tolerance:
            return updated
        values = updated
    raise RuntimeError("policy evaluation did not converge")


def value_iteration(model, n_states, n_actions, gamma=.99, tolerance=1e-10,
                    max_iterations=10000):
    if not 0 <= gamma < 1:
        raise ValueError("gamma must be in [0, 1)")
    values, residuals = np.zeros(n_states), []
    for _ in range(max_iterations):
        updated = action_values(model, values, n_actions, gamma).max(1)
        residuals.append(float(np.max(np.abs(updated - values))))
        values = updated
        if residuals[-1] < tolerance:
            policy = action_values(model, values, n_actions, gamma).argmax(1)
            return values, policy, residuals
    raise RuntimeError("value iteration did not converge")


def policy_iteration(model, n_states, n_actions, gamma=.99, tolerance=1e-10,
                     max_iterations=10000):
    actions, residuals = np.zeros(n_states, dtype=int), []
    for _ in range(max_iterations):
        policy = np.eye(n_actions)[actions]
        values = evaluate_policy(model, policy, gamma, tolerance, max_iterations)
        q = action_values(model, values, n_actions, gamma)
        improved = q.argmax(1)
        residuals.append(float(np.max(np.abs(q.max(1) - values))))
        if np.array_equal(actions, improved):
            return values, actions, residuals
        actions = improved
    raise RuntimeError("policy iteration did not converge")
