"""First-visit Monte Carlo control 的回合更新。"""


def first_visit_update(q, counts, episode, gamma=.99):
    # 先逆序求 return，再正序判重，避免误写成 last-visit MC。
    returns = [0.] * len(episode)
    total = 0.
    for index in reversed(range(len(episode))):
        total = episode[index][2] + gamma * total
        returns[index] = total
    visited, updated = set(), []
    for (state, action, _), total in zip(episode, returns):
        if (state, action) in visited:
            continue
        visited.add((state, action))
        updated.append((total, q[state, action]))   # (目标 G, 更新前的估计 Q)，仅供记录
        counts[state, action] += 1
        q[state, action] += (total - q[state, action]) / counts[state, action]
    return updated
