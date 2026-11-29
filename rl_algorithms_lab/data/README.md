# 数据来源

`examples/FrozenLake-v1/` 和 `examples/CartPole-v1/` 是 `prepare_data.py` 本地生成的数据；各 100 个完整的标准评估长度回合，行为策略为均匀随机，起始种子 31415。没有外部数据下载或人工标注。

- `random_transitions.npz`：实际交互转移，使用 `np.load(..., allow_pickle=False)` 读取。
- `random_episodes.csv`：每回合回报和长度。
- `metadata.json`：环境、种子、用途、交互步数。
- FrozenLake 的 `mdp.json`：完整状态转移概率、奖励及终止标记。

训练时各算法会使用自己的在线交互数据，位于 `../runs/<run>/train_transitions.npz`；评估轨迹位于独立的 `eval_transitions.npz`。随机样例没有被用作 PPO / REINFORCE 的离线训练集。

字段含义和读取代码见 [主 README](../README.md#5-数据集与输出文件)。
