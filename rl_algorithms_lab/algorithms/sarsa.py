"""On-policy SARSA: 下一动作来自实际的 ε-greedy 行为策略。"""


def sarsa_update(q, state, action, reward, next_state, next_action, terminated,
                 alpha=.1, gamma=.99):
    target = reward + gamma * (not terminated) * q[next_state, next_action]
    q[state, action] += alpha * (target - q[state, action])
    return target          # 仅供记录损失的组成：target = r + bootstrap
