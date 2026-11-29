"""TD(0) 预测给定策略的 V(s)，本身不执行策略改进。"""


def td_update(values, state, reward, next_state, terminated, alpha=.1, gamma=.99):
    target = reward + gamma * (not terminated) * values[next_state]
    values[state] += alpha * (target - values[state])
    return target          # 仅供记录损失的组成：target = r + bootstrap
