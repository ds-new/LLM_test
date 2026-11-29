"""Off-policy Q-learning: 下一状态取 max，而非采样的下一动作。"""


def q_learning_update(q, state, action, reward, next_state, terminated,
                      alpha=.1, gamma=.99):
    target = reward + gamma * (not terminated) * q[next_state].max()
    q[state, action] += alpha * (target - q[state, action])
    return target          # 仅供记录损失的组成：target = r + bootstrap
