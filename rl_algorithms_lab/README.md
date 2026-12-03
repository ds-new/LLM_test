# 从 DP 到 PPO / TRPO：强化学习算法、数据与训练测试

本目录从零实现 **DP、MC、TD(0)、SARSA、Q-learning、DQN、Policy Gradient（REINFORCE）、PPO-Clip、TRPO**。DP 同时提供价值迭代和策略迭代。算法更新由本项目实现，使用 NumPy / PyTorch 做数值计算，使用 Gymnasium 提供标准环境，没有调用现成强化学习算法库。

> **想真正掌握这些算法，从 [LEARNING_PATH.md](LEARNING_PATH.md) 开始。** 它把工程组织成 8 个阶段的课程（另有阶段 6b：信任域与 TRPO）：
> 每阶段 = 公式与代码位置 → `exercises/` 挖空练习（自动判题）→ `experiments/` 经典现象复现 → 自测题。
> 最后一阶段 `llm_rl/` 在玩具"可验证奖励"任务上对比 REINFORCE / RLOO / GRPO / PPO，并对照 verl 配置。
> 这三部分只依赖 numpy + matplotlib，几秒到几分钟就能跑完：
>
> ```bash
> python -m rl_algorithms_lab.exercises.check          # 27 道练习的进度与下一题
> python -m rl_algorithms_lab.experiments              # 8 个小实验（含 TRPO vs PPO、损失解剖），图片在 runs/experiments/
> python -m rl_algorithms_lab.llm_rl.train --compare   # LLM 风格 RL 对比，输出在 runs/llm_rl/
> ```

原有八种算法已实际完成训练、保存与重新加载评估（TRPO 为新增算法，torch 版尚无落盘结果；numpy 版 TRPO vs PPO 的多种子对比见 LEARNING_PATH 阶段 6b）。结果入口：

- [种子 0 的完整实验结果](runs/benchmark_seed0/RESULTS.md)
- [额外种子 1、2 的实验结果](runs/benchmark_seeds1_2/RESULTS.md)
- [数据样例](data/examples/)。每个运行目录在本地还保存了完整的训练与评估轨迹（`*.npz`）、逐回合 / 逐次更新的日志和模型权重；为控制仓库体积，仓库里的两份基准结果只保留报告、汇总、配置和图，其余文件重新运行即可生成。
- [8 个小实验的结果图、逐图分析与算法对比结论](#9-实验结果图与分析)：图片保存在 [`figures/`](figures/)。
- [Bug Hunt：从训练曲线找 bug 的练习](bug_hunt/README.md)。
- [每个算法卡在哪：九种算法的失败曲线](#11-每个算法卡在哪失败曲线)：每个算法在自己的弱点上实际跑到失败，以及下一个算法改动后的结果。
- [GRPO 及其后继：DAPO、GSPO、GiGPO、GIPO](#12-grpo-及其后继dapogspogigpogipo)：与前面算法的对比、GRPO 卡在哪、每个后继自己的坑。

## 1. 算法与对应训练数据

强化学习通常通过与环境交互产生训练数据。这里把每次交互得到的 `(state, action, reward, next_state, terminated, truncated)` 保存为可检查的 `.npz` 数据集；训练和评估分别落盘。PPO、TRPO 和 REINFORCE 需要当前策略的新轨迹，不能直接反复训练任意固定随机数据集。

| 算法 | 实现文件 | 环境 / 数据 | 学习目标 |
|---|---|---|---|
| DP | `algorithms/dp.py` | FrozenLake 的完整转移模型 `mdp.json` | 已知模型的最优价值与策略 |
| MC | `algorithms/mc.py` | FrozenLake 的完整在线回合 | 首次访问 MC 控制，样本均值更新 Q |
| TD(0) | `algorithms/td.py` | FrozenLake 均匀随机策略的轨迹 | 固定策略的 V，和精确策略评估比较 RMSE |
| SARSA | `algorithms/sarsa.py` | FrozenLake 的 ε-greedy 轨迹 | On-policy Q 控制 |
| Q-learning | `algorithms/q_learning.py` | FrozenLake 的 ε-greedy 轨迹 | Off-policy Q 控制 |
| DQN | `algorithms/dqn.py` | CartPole 在线轨迹、经验回放 | 用神经网络拟合 Q |
| Policy Gradient | `algorithms/policy_gradient.py` | CartPole 当前策略的完整回合 | REINFORCE 直接优化策略 |
| PPO | `algorithms/ppo.py` | CartPole 当前策略的 rollout | PPO-Clip + GAE + 价值网络 |
| TRPO | `algorithms/trpo.py` | CartPole 当前策略的 rollout（与 PPO 相同） | KL 信任域内的自然梯度：共轭梯度 + Fisher-向量积 + 线搜索 |

FrozenLake 默认使用官方 4×4 地图，**关闭打滑**，16 个状态、4 个动作，到达目标奖励 1，其他奖励 0。可加 `--slippery` 开启随机转移。CartPole 使用 `CartPole-v1`，4 维观测、2 个动作，每回合最多 500 步。环境定义见 [FrozenLake 官方文档](https://gymnasium.farama.org/environments/toy_text/frozen_lake/) 和 [CartPole 官方文档](https://gymnasium.farama.org/environments/classic_control/cart_pole/)。

## 2. 安装与一键运行

**以下命令均在仓库根目录（包含 `rl_algorithms_lab/` 的那一层，例如 `LLM_test`）执行。** 推荐 Python 3.11 / 3.12。

```bash
python3.12 -m venv rl_algorithms_lab/.venv
source rl_algorithms_lab/.venv/bin/activate
python -m pip install -r rl_algorithms_lab/requirements.txt

# 单元与端到端测试
python -m pytest rl_algorithms_lab/tests -q

# 一键：先测试，再训练全部算法并生成结果表
bash rl_algorithms_lab/run_all.sh --profile standard
```

本机已创建可直接使用的 `rl_algorithms_lab/.venv`（venv 里记录的是解释器的绝对路径，整个目录拷到另一台机器或另一个用户目录后就会失效，需按上面的命令重建）。如果不激活环境：

```bash
rl_algorithms_lab/.venv/bin/python -m rl_algorithms_lab.train --algo ppo
```

也可指定现有解释器：

```bash
PYTHON_BIN=/absolute/path/to/python bash rl_algorithms_lab/run_all.sh --profile quick
```

运行环境已记录在 `requirements-local.lock.txt` 和每次运行的 `summary.json`。本机验证使用 Python 3.12.13、PyTorch 2.14.1、NumPy 2.5.4、Gymnasium 1.4.0、CPU。通用依赖范围见 `requirements.txt`；锁文件记录本机完整安装版本，跨平台安装 PyTorch 时应选对应平台的 wheel。

### 三种运行预算

| profile | 表格算法训练回合 | 神经网络算法训练步数 | 独立评估回合 | 用途 |
|---|---:|---:|---:|---|
| smoke | 20 | 256 | 2 | 验证整条训练 / 保存 / 评估流程，不能据此判断效果 |
| quick | 3,000 | 5,000 | 10 | 快速观察学习过程，不保证收敛 |
| standard | 15,000 | 60,000 | 30 | 本次实际运行的教学基准 |

DP 按 Bellman 残差收敛，不受回合数预算约束。REINFORCE 必须收完整回合，因此实际步数可能比预算多最多 499 步。DQN、PPO 和 TRPO 恰好运行指定步数，尾部不完整回合会在元数据中标明。

```bash
# 全部九种算法，只运行很小的冒烟预算
bash rl_algorithms_lab/run_all.sh --profile smoke

# 多个训练种子，用于观察训练随机性的影响
python -m rl_algorithms_lab.benchmark --profile standard --seeds 0 1 2

# 只运行神经网络算法
python -m rl_algorithms_lab.benchmark --algorithms dqn policy-gradient ppo trpo

# 只对比 PPO 与 TRPO（3 个种子），再画出训练曲线与每次更新的 KL
python -m rl_algorithms_lab.benchmark --algorithms ppo trpo --seeds 0 1 2
python -m rl_algorithms_lab.visualize --suite <上一步打印的输出目录>   # 生成 compare_policy_updates.png
```

默认输出目录自动包含时间戳。显式 `--output` 必须指定新目录，防止覆盖已有模型。`benchmark --resume` 只跳过**配置完全一致且已有 `summary.json` 的完成任务**；它不是恢复优化器或继续训练的功能。

## 3. 单独训练与模型评估

```bash
python -m rl_algorithms_lab.train --algo dp --dp-method value-iteration
python -m rl_algorithms_lab.train --algo dp --dp-method policy-iteration
python -m rl_algorithms_lab.train --algo mc --episodes 15000
python -m rl_algorithms_lab.train --algo td --episodes 15000
python -m rl_algorithms_lab.train --algo sarsa --episodes 15000
python -m rl_algorithms_lab.train --algo q-learning --episodes 15000
python -m rl_algorithms_lab.train --algo dqn --steps 60000
python -m rl_algorithms_lab.train --algo policy-gradient --steps 60000
python -m rl_algorithms_lab.train --algo ppo --steps 60000
python -m rl_algorithms_lab.train --algo trpo --steps 60000

# TRPO 的信任域参数：KL 上限 δ、共轭梯度迭代次数、Fisher 阻尼
python -m rl_algorithms_lab.train --algo trpo --max-kl 0.03 --cg-iters 10 --cg-damping 0.1

# 消融开关：Double DQN 目标；REINFORCE 减去 batch 平均回报作为 baseline
python -m rl_algorithms_lab.train --algo dqn --double-dqn
python -m rl_algorithms_lab.train --algo policy-gradient --pg-baseline mean

# 随机打滑的 FrozenLake，需要重新观察训练预算是否足够
python -m rl_algorithms_lab.train --algo q-learning --slippery --episodes 50000

# 加载已经训练好的模型，在新的随机种子上评估
python -m rl_algorithms_lab.evaluate \
  rl_algorithms_lab/runs/benchmark_seed0/ppo \
  --episodes 100 --seed-start 2000000 \
  --output rl_algorithms_lab/runs/benchmark_seed0/ppo/extra_evaluation.json
```

CPU 为默认设备，小模型不需要 GPU。也可设置 `--device cuda` 或 `--device mps`，前提是当前 PyTorch 支持对应设备。跨设备与跨版本不保证逐位一致。

常用参数：`--seed`、`--gamma`、`--alpha`、`--epsilon-start`、`--epsilon-end`、`--learning-rate`、`--hidden`、`--batch-size`、`--eval-episodes`。完整参数见：

```bash
python -m rl_algorithms_lab.train --help
```

DQN 默认学习率 `1e-3`，两个 64 维 ReLU 隐藏层，回放容量 50,000，预热 1,000 步，每 4 个环境步更新一次，每 250 次优化同步目标网络，batch 64，Huber loss。ε 在前半训练预算从 1 降到 0.05。

REINFORCE 默认学习率 `3e-3`，两个 64 维 Tanh 隐藏层，每批最多 8 个完整回合；使用原始 reward-to-go，无 critic、无奖励标准化。

PPO 默认学习率 `3e-4`，独立 actor / critic 各有两个 64 维 Tanh 隐藏层，rollout 1,024 步，10 轮 minibatch 更新，batch 64，GAE λ=0.95，clip=0.2，entropy coefficient=0.01，value loss coefficient=0.5，梯度范数上限 0.5。`train_updates.csv` 中 `approx_kl` 是各 minibatch 更新前的 k3 估计的平均，`kl` 是整轮更新后整批状态上的精确 KL(π_old‖π_new)。

TRPO 与 PPO 共用网络、初始化、rollout 1,024 步、GAE λ=0.95 和优势标准化，只是策略更新不同：每批数据只做一次整批更新，`max_kl=0.01`（δ），共轭梯度 10 步，Fisher 阻尼 0.1，回溯线搜索每次 ×0.8、最多 10 次，全部失败则本批不更新策略；无熵奖励。critic 单独用 Adam 训练，设置与 PPO 的价值项相同（学习率 `3e-4`、10 轮、batch 64、0.5·MSE、梯度范数上限 0.5）。`train_updates.csv` 记录 `kl`（必然 ≤ max_kl）、`step_fraction`（0 表示整批放弃）、`surrogate_gain` / `expected_gain`、`backtracks`、`entropy`，以及 `loss`（此处为 critic 的价值损失）。

## 4. 更新公式与阅读顺序

建议先读 `envs.py → algorithms/dp.py → mc.py → td.py → sarsa.py → q_learning.py`，再读 `models.py → dqn.py → policy_gradient.py → ppo.py → trpo.py`。表格算法共享的采样流程在 `tabular_train.py`，总调度在 `train.py`。

令 `m = 1 - terminated`：

1. **DP**：`Q(s,a) = Σ P(s'|s,a) [r + γ m V(s')]`。价值迭代令 `V(s)=max_a Q(s,a)`；策略迭代交替做策略评估和贪心改进。
2. **MC**：`G_t = Σ γ^k r_(t+k+1)`。每回合仅更新每个 `(s,a)` 的第一次出现，以历史 return 的样本均值估计 Q；ε-greedy 行为策略随学习变化。
3. **TD(0)**：`V(s) ← V(s) + α [r + γ m V(s') - V(s)]`。本项目估计均匀随机策略的价值，不把 TD 预测误当成控制算法。
4. **SARSA**：`Q(s,a) ← Q(s,a) + α [r + γ m Q(s',a') - Q(s,a)]`，下一动作 `a'` 由当前 ε-greedy 策略实际采样。
5. **Q-learning**：将 SARSA 目标中的 `Q(s',a')` 换成 `max_b Q(s',b)`。
6. **DQN**：用回放样本最小化 `Huber(Q_θ(s,a), r + γ m max_b Q_target(s',b))`。目标不参与梯度，目标网络定期同步。实现原则参考 [PyTorch DQN 教程](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html)。
7. **REINFORCE**：最小化 `-mean_episodes Σ_t γ^t log π_θ(a_t|s_t) G_t`。每次参数更新只使用该版本策略采集的新完整回合。这里优化 CartPole 最多 500 步的有限回合回报，时间上限处不引入 critic。
8. **PPO-Clip**：`ratio = exp(logπ_new - logπ_old)`；策略损失是 `-mean(min(ratio*A, clip(ratio,1-ε,1+ε)*A))`，另加价值 MSE 和熵项。优势采用 GAE。公式参考 [OpenAI Spinning Up PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html)。
9. **TRPO**：最大化替代目标 `L(θ) = mean(ratio*A)`，约束 `mean_s KL(π_old‖π_θ) ≤ δ`。在 θ_old 处取 `L ≈ gᵀΔ`、`KL ≈ ½ΔᵀFΔ`（F 为 Fisher 矩阵 = KL 的 Hessian），得 `Δ = sqrt(2δ / gᵀF⁻¹g) · F⁻¹g`；`F⁻¹g` 由共轭梯度求得，只用 Fisher-向量积（对 `∇KL·v` 再求一次导），然后回溯线搜索保证真实 KL ≤ δ 且 L 变大。公式参考 [OpenAI Spinning Up TRPO](https://spinningup.openai.com/en/latest/algorithms/trpo.html)。同一算法的纯 numpy 版（带逐项梯度检验）在 `experiments/trpo_vs_ppo.py`。

### 终止、截断与回合边界

- `terminated=True`：环境自身进入终止状态，TD / SARSA / Q-learning / DQN / PPO / TRPO 的目标不 bootstrap。
- `truncated=True`：例如时间上限，以上 bootstrap 算法仍使用**重置前末状态**的价值。
- PPO / TRPO 的 GAE 在终止或截断处切断递推，不能把 reset 后的新回合优势接到前一回合。rollout 结束也保留末状态 bootstrap。
- MC 训练将采样上限放宽为 10,000 步以取得完整回合。如果仍发生截断就明确报错；不会把截断轨迹当作完整 MC 样本。评估使用 FrozenLake 标准 100 步上限。
- FrozenLake 的 DP / TD 精确价值对照对应底层 MDP，不把外部 TimeLimit 当吸收终止；标准评估仍受 100 步上限约束。

这些处理遵循 [Gymnasium 时间上限说明](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)。

## 5. 数据集与输出文件

已有 `data/examples/` 包含两个环境各 100 个随机策略回合及 FrozenLake 完整 MDP，便于了解数据格式。可生成新的样例集：

```bash
python -m rl_algorithms_lab.prepare_data \
  --output rl_algorithms_lab/data/my_examples --episodes 100 --seed 31415
```

随机样例用于数据格式演示。**实际训练数据由每个算法自己的采样策略生成并保存**，没有把随机示例集宣称为 PPO / REINFORCE 的离线训练数据。DQN 的训练 minibatch 从在线回放池抽样，保存的轨迹文件记录全部在线交互，不代表每条样本都被等次数使用。

一次训练的目录内容：

```text
runs/<run>/
├── config.json              # 完整运行配置
├── model.npz / model.pt     # 表格参数 / 网络参数；不包含优化器恢复状态
├── mdp.json                 # 表格环境完整转移模型；DP 直接读入此模型
├── train_transitions.npz    # 在线训练数据（DP 无此文件）
├── eval_transitions.npz     # 独立评估数据
├── train_episodes.csv       # 每回合回报、长度、终止原因
├── train_updates.csv        # 有相应指标时生成：loss 及其各组成部分 / RMSE / Bellman 残差（列名见第 6 节）
├── eval_episodes.csv        # 每个测试回合的结果
├── dataset.json             # 数据来源、字段、种子及尾部不完整回合长度
├── summary.json             # 最终测试指标、随机基线、耗时、依赖版本
├── training.png             # 训练回报与学习指标曲线
└── loss_components.png      # 损失的每个组成部分随训练的变化（有 train_updates.csv 时生成）
```

轨迹字段：

| 字段 | 含义 |
|---|---|
| `observations` | 当前状态；FrozenLake 为整数，CartPole 为 4 维向量 |
| `actions` | 离散动作整数 |
| `rewards` | 此步环境原始奖励 |
| `next_observations` | 此步之后、任何 reset 之前的状态 |
| `terminated` | 环境是否真正终止，bool |
| `truncated` | 是否因外部时间限制结束，bool |
| `episode_ids` | 所属回合编号，从 0 开始 |

```python
import numpy as np

path = "rl_algorithms_lab/runs/benchmark_seed0/ppo/train_transitions.npz"
with np.load(path, allow_pickle=False) as data:
    print({key: data[key].shape for key in data.files})
    print(data["observations"][:3], data["actions"][:3], data["rewards"][:3])
```

训练环境只在开始时用训练种子初始化，之后沿同一随机流 reset。自动评估使用另一环境，回合种子从 `1_000_000 + training_seed * 10_000` 开始；评估轨迹不参与参数更新。所有控制算法评估时取贪心动作；TD 保持它所预测的固定随机策略。随机基线与训练后策略使用相同的评估环境种子，但各自的动作序列不同。

评估采用最终参数，没有按测试集挑选最佳 checkpoint。对固定、无打滑的 FrozenLake，同一策略的评估轨迹是确定的，因此 30 个回合成功率 100% 仅表明解决了这张已训练地图，**不代表对新地图的泛化**。CartPole 的评估随机性来自独立的初始状态。

## 6. 训练前后效果可视化

训练结束时会自动生成 `training.png`（训练过程曲线）。若要对比**随机策略 vs 训练后策略**、**训练初期 vs 末期**，或在一套 benchmark 里横向对比算法：

```bash
# 整套 benchmark（生成 compare_before_after.png 与 compare_learning_curves.png）
python -m rl_algorithms_lab.visualize --suite rl_algorithms_lab/runs/benchmark_seed0

# 单个算法（生成 before_after.png：评估箱线图 + FrozenLake 策略箭头图等）
python -m rl_algorithms_lab.visualize --run rl_algorithms_lab/runs/benchmark_seed0/ppo
```

FrozenLake 控制类算法会在单 run 图中用箭头显示贪心策略；TD(0) 显示价值 RMSE 曲线与 `V(s)` 热力图。suite 中有新版 PPO / TRPO 运行（`train_updates.csv` 带 `kl` 列）时，还会生成 `compare_policy_updates.png`：按环境步数对齐的训练曲线，以及每次策略更新的真实 KL（TRPO 有 max_kl 硬上限，PPO 没有）。

### 损失的各个组成部分

每种算法除了总 `loss`，还把损失的每一项（以及目标的拆分）写进 `train_updates.csv`。图的布局都是"每行一个算法：第一列训练回报，其后每列一个组成部分"。

```bash
# 不需要 torch / gymnasium：九种算法 + llm_rl 四种算法，20–40 秒，生成 runs/experiments/loss_anatomy_{tabular,cartpole,llm}.png（快照与解读见第 9.8 节）
python -m rl_algorithms_lab.experiments.loss_anatomy

# torch 版真实训练：train.py 结束时自动生成 loss_components.png；也可以对已有运行补画
python -m rl_algorithms_lab.visualize --run rl_algorithms_lab/runs/benchmark_seed0/dqn      # → loss_components.png
python -m rl_algorithms_lab.visualize --suite rl_algorithms_lab/runs/benchmark_seed0        # → compare_loss_components.png
python -m rl_algorithms_lab.llm_rl.train --compare                                          # 输出目录里的 loss_components.png
```

| 算法 | 损失 = 各项之和 | `train_updates.csv` 中的列 |
|---|---|---|
| DP | 没有梯度损失，看 Bellman 残差 `max\|TV − V\|` | `bellman_residual` |
| MC | `½(G − Q)²`（样本均值更新 = 步长 1/N 的 SGD） | `loss`、`target`（=G）、`estimate`、`epsilon` |
| TD(0) / SARSA / Q-learning | `½δ²`，`δ = r + bootstrap − 估计`；bootstrap 依次为 `γV(s')`、`γQ(s',a')`、`γ·max Q(s',·)` | `loss`、`target`、`target_reward`、`target_bootstrap`、`estimate`，以及 `value_rmse`（TD）或 `epsilon` |
| DQN | `Huber(Q(s,a) − y)`，`y = r + γ·m·max Q_target(s')`，y 不回传梯度 | 同上，另有 `td_abs`、`huber_linear_frac`（\|δ\|>1 进入线性区的比例）、`grad_norm`（裁剪前） |
| REINFORCE | `−Σ γᵗ·log π(a\|s)·(G − b) / 回合数` | `loss`、`log_prob`、`return_weight`（γᵗ(G−b) 均值）、`entropy`（不在损失里）、`grad_norm` |
| PPO | `policy_loss + 0.5·value_loss − entropy_coef·entropy` | 各项及 `kl`（更新后精确 KL）、`approx_kl`、`clip_frac`（梯度被 clip 置 0 的样本比例） |
| TRPO | 策略没有标量损失：`max L(θ)` s.t. `KL ≤ max_kl`；critic 单独 `0.5·MSE` | `surrogate_gain` / `expected_gain`（实际 / 一阶预测的 ΔL）、`kl`、`step_fraction`、`loss`（critic）、`entropy` |
| llm_rl | `actor_loss = pg_loss + kl_term + entropy_term`（同一组 token 聚合权重）；PPO 的 KL 在奖励里（`kl_reward`），critic 单独训练（`critic_loss`） | 写在 `*_metrics.csv` |

读图时最容易误判的几点（数字来自上面的实验，种子 0）：

- **损失变大 ≠ 学坏了**。DQN 的 Huber 损失从 0.07 涨到 0.6，是因为回归目标 y 从 ≈3 涨到 ≈47（CartPole 每步奖励恒为 1，y 几乎全部来自 bootstrap 项），误差的绝对尺度跟着变大；REINFORCE 的损失从 ≈190 涨到 ≈2900，因为回合变长后每回合的项数和每项的权重 γᵗG 都变大。MC、SARSA 的损失先升后降：MC 的 G 要么是 γᵏ（到达终点）、要么是 0（掉进洞），方差 ∝ p(1−p)，成功率到 0.4 附近时损失最大；SARSA 的 a' 按 ε-greedy 采样，Q 值已经拉开差距而 ε 还没降下来时，目标抖得最厉害。
- **损失接近 0 ≠ 没在学**。RLOO / GRPO 的优势在组内中心化，PPO 的优势在 batch 内标准化，ρ≈1 时策略项本来就 ≈ 0，有用的是它的梯度；反过来，无 baseline 的 REINFORCE（llm_rl）里 `pg_loss ≈ −平均奖励`，收敛到 −0.98 只是在复述正确率。
- **PPO 的总损失几乎就是价值项**（训练初期 35.6 中价值项占 35.65，策略项只有 −0.01，熵项 −0.007），看总损失判断不了策略学得怎样。critic 损失（PPO / TRPO / llm_rl PPO）趋于 0 衡量的是与自身 bootstrap 目标的一致性：CartPole 稳定撑满 500 步后，各状态价值都 ≈ 1/(1−γ) = 100，回归目标几乎是常数。
- **TD 误差为 0 的只有 Q-learning**：确定性环境里 max 目标让 ½δ² 降到 1e-28；SARSA 的目标用 ε-greedy 实际采样的 a'，误差一直 > 0；TD(0) 评估随机策略，目标本身有随机性，½δ² 不会消失。常数步长 α=0.1 下 V 也不会收敛到一点：RMSE 降到约 0.02 后在 0.013–0.045（10%–90% 分位）间抖动，第 7 节的最终值 0.0073 恰好是这次运行中最低的一个记录点，换一个停止时刻就会是 0.02 左右。
- **REINFORCE 的梯度范数（20–930）远大于裁剪上限 1**：每一步都被裁剪，实际只用了梯度方向，损失的绝对大小不影响步长。
- **llm_rl**：KL 项随策略远离参考模型而增大（GRPO 训练末期它已大于策略项，所以总损失由负转正），熵从约 1.35 降到 0.2–0.4（熵塌缩）；PPO 的 KL 不在损失里，看 `kl_reward`。

预测题、完整参考表与自测题见 LEARNING_PATH.md 的"横向复盘：损失解剖"。

## 7. 已运行结果与测试覆盖

完整逐运行数据见上方结果报告。种子 0、标准预算、30 个独立评估回合：

| 算法 | 结果 |
|---|---|
| DP / MC / SARSA / Q-learning | FrozenLake 成功率均为 100% |
| TD(0) | 价值 RMSE：零初始化 0.124155 → 训练后 0.007257（停止时刻的值；常数步长下训练后段在 0.013–0.045 间抖动，见第 6 节） |
| DQN | CartPole 回报 95.867 ± 2.109 |
| REINFORCE | CartPole 回报 453.900 ± 35.013 |
| PPO | CartPole 回报 500.000 ± 0.000 |
| 随机策略 | CartPole 回报 21.267 |

`±` 是评估回合间标准差，不是训练种子间误差或置信区间。DQN 这轮预算下已有改进但未达到 CartPole 的高分水平；各算法学习效率与稳定性不能仅凭一个训练种子排名。额外种子使用同一套配置，所有结果均保留在报告中。

TRPO 是在上述结果之后新增的，torch 版还没有落盘的 benchmark 结果。纯 numpy 版（与 torch 版同超参，CartPole 动力学与 gymnasium 逐位一致）在 5 个种子 × 6 万步上的对比：TRPO（δ=0.01）训练回报首次达到 475 的中位步数为 40k，295 次更新的真实 KL 全部 ≤ 0.01；PPO（10 轮）为 51k，3% 的更新 KL 超过 0.01；PPO（40 轮）为 18k，16% 的更新超过 0.01。完整表格与解读见 LEARNING_PATH.md 阶段 6b。

测试覆盖：已知小 MDP 的精确解、策略概率加权、MC 首次访问、SARSA 与 Q-learning 的目标差异、终止 mask、经验回放环形覆盖、折扣 return、GAE 截断与回合隔离、PPO 正负优势裁剪、九种算法的训练 / 保存 / 重新加载评估、轨迹连续性、配置校验与输出覆盖保护；TRPO 另有：共轭梯度对照直接求解、Fisher-向量积对照显式 KL Hessian、线搜索后 KL ≤ max_kl 且无效步被拒绝（`test_deep.py`），以及 numpy 版的 MLP 前向/反向模式导数、Fisher-向量积、CartPole 与 gymnasium 逐位对照、参数化不变性和短程训练（`test_trpo.py`，只依赖 numpy）。损失分解另有（`test_loss_components.py`，只依赖 numpy）：FrozenLake numpy 版与 gymnasium 的转移模型和轨迹逐项对照、表格算法 `target_reward + target_bootstrap = target`、Q-learning 的 TD 误差收敛到 0 而 SARSA 不会、numpy 版 DQN Huber 损失与 REINFORCE 损失的梯度对照数值梯度、PPO 与 llm_rl 的总损失等于各项之和、TRPO 每次更新 KL ≤ max_kl、torch 版各算法记录了图中用到的每一列，以及三种损失分解图的生成。失败曲线另有（`test_failure_modes.py`，只依赖 numpy）：打滑 FrozenLake 的转移模型（装了 gymnasium 时与官方逐项对照）、DP 在错的模型上收敛而真实成功率低于 0.1、MC 只在回合结束时更新而 SARSA 每步更新、贪心路径的计分、表格 CartPole 的表项覆盖率，以及三张失败曲线图在很小预算下的生成。GRPO 的后继另有（`test_group_po.py`，只依赖 numpy）：四种代理目标（裁剪上下界不同、序列级裁剪、高斯权重、不加限制）的梯度对照数值梯度，GIPO 的乘子不超过 exp(σ²/2)，逐 token 裁剪会拆开一条回答而序列级裁剪不会，动态采样只留下有对有错的组，GiGPO 的步级优势只在同状态的 token 之间比较，精确正确率与蒙特卡洛一致，八种算法都能训练且损失三项之和等于总损失，wandb 回调逐步上报；以及 `group_po.py` 的 DP / 表格价值方法、FrozenLake 与 CartPole 回放实验和三张图在很小预算下的生成。原有四种算法的训练结果与改动前逐位相同。

这是一套面向学习的离散动作实现。当前神经网络入口固定用于 CartPole，表格入口固定用于 FrozenLake；没有实现连续动作 PPO、并行采样或离线 RL。LLM 场景的 PPO / GRPO / RLOO 以表格策略的形式在 `llm_rl/` 中演示（见 LEARNING_PATH.md 阶段 7）。

注：`Config` 先后新增了 `double_dqn`、`pg_baseline` 以及 TRPO 的 `max_kl`、`cg_iters`、`cg_damping` 字段（默认值不影响原有算法）。旧运行目录仍可用 `evaluate` 加载；但对旧 suite 使用 `benchmark --resume` 会因配置字典不同而拒绝复用。

## 8. 硬件配置

这个工程的所有模型都很小：CartPole 的 actor / critic 各约 4.6k 个参数，FrozenLake 是 16×4 的表，`llm_rl/` 是查表策略。**不需要 GPU**，普通笔记本 CPU 就够。

| 项目 | 最低 | 推荐 |
|---|---|---|
| CPU | 任意 64 位双核（x86_64 或 Apple Silicon） | 4 核以上：可以同时开几个进程跑不同种子 |
| 内存 | 4 GB | 8 GB |
| 磁盘 | 约 2 GB（venv + 运行结果） | SSD |
| GPU | 不需要 | 不需要 |
| 软件 | Python 3.11 / 3.12；numpy 部分在 3.10 上也能跑 | 与 `requirements-local.lock.txt` 相同的版本 |

实测耗时：

| 任务 | Apple Silicon Mac（Linux 虚拟机，Python 3.10） | 2 核 Xeon 2.1 GHz（Python 3.13） |
|---|---:|---:|
| 27 道练习判题 | 0.1 s | 0.2 s |
| 6 个原有小实验 | 约 25 s | 约 47 s |
| TRPO vs PPO（3 种子） | 56 s | 105 s |
| 损失解剖（loss_anatomy） | 17 s | 37 s |
| 失败曲线（failure_modes，不在默认列表里） | 115 s | 239 s |
| GRPO 及其后继（group_po，不在默认列表里） | 约 110 s（4 个进程） | 297 s（2 个进程） |
| `llm_rl --compare` | 2.3 s | 3 s |
| benchmark 中 5 个表格算法（standard 预算，含评估与作图） | 5 s，结果目录 3 MB | — |

纯 numpy 部分的峰值内存约 130 MB。torch 部分（CartPole 上的 DQN / REINFORCE / PPO / TRPO 与 `test_deep.py`）未实测，按计算量估计：每个算法 6 万步在笔记本 CPU 上约几十秒，整套 standard 预算（9 个算法、1 个种子）几分钟内完成；单个进程峰值内存主要是 PyTorch 本身，约 0.5–1 GB。每次运行的真实耗时记录在 `summary.json` 的 `training_seconds`。磁盘方面，CPU 版 PyTorch 安装后约几百 MB；**Linux 上直接 `pip install torch` 默认会带上数 GB 的 CUDA 依赖**，只用 CPU 时可以改用官方 CPU 源：`pip install torch --index-url https://download.pytorch.org/whl/cpu`。每个 CartPole 运行目录（含完整轨迹 npz 和图）约几 MB。

几点说明：

- `train.py` 设置了 `torch.set_num_threads(1)`，每个运行只用一个核；benchmark 按顺序执行，多核的收益来自你自己并行启动多个种子。
- `--device cuda` / `--device mps` 可用，但这里会**更慢**：rollout 每一步都是 batch=1 的前向，并且立刻 `float(...)` 取回 CPU，GPU 的启动与同步开销远大于计算本身。
- 真正的 LLM 后训练（verl + Megatron / SGLang 那一类）才需要多卡 GPU；`llm_rl/` 只是把同样的训练结构缩小到能在 CPU 上几秒跑完。

## 9. 实验结果图与分析

`figures/` 保存了 `python -m rl_algorithms_lab.experiments` 全部 8 个小实验的结果图，共 10 张。它们都用各实验的默认参数，在 x86_64 + numpy 2.5 + matplotlib 3.11 上生成；这些实验只依赖 numpy + matplotlib。自己重跑时图片写到 `runs/experiments/`（已在 `.gitignore` 中），不会覆盖这里的快照，可以直接拿来对照。

在 Apple Silicon Mac 的 Linux 虚拟机（numpy 2.2.6）上重跑核对过：只有 CartPole 上的 PPO / TRPO 结果不同，因为浮点误差会在训练中被放大，影响 9.7 的后两张子图和 9.8 的 CartPole 图（例如 PPO-10 的 3 个种子都在 49k 步达到 475，这里是 56k 步、3 个种子中 2 个达到）；其余图中的数字逐位相同，各图的结论都不变。

| 节 | 图片 | 实验 | 对应学习阶段 | 耗时 |
|---|---|---|---|---|
| 9.1 | `bandit_exploration.png` | 多臂老虎机：探索与利用 | 阶段 0 | 1–2 s |
| 9.2 | `mc_vs_td.png` | MC 与 TD(0)：偏差与方差 | 阶段 2 | 约 1 s |
| 9.3 | `cliff_sarsa_vs_q.png` | 悬崖行走：SARSA 与 Q-learning | 阶段 3 | 10–16 s |
| 9.4 | `maximization_bias.png` | 最大化偏差与 Double Q-learning | 阶段 3 | 7–12 s |
| 9.5 | `pg_baseline_variance.png` | 策略梯度的 baseline：RLOO / GRPO | 阶段 5 | 7–14 s |
| 9.6 | `ppo_clip_and_kl.png` | PPO-Clip 目标与 KL 估计器 | 阶段 6 | 不到 1 s |
| 9.7 | `trpo_vs_ppo.png` | TRPO 与 PPO | 阶段 6b | 1–2 min |
| 9.8 | `loss_anatomy_{tabular,cartpole,llm}.png` | 损失解剖：每种算法损失的每一项 | 横向复盘：损失解剖 | 17–40 s |
| 9.9 | — | 算法对比结论（综合以上实验） | — | — |

耗时是 Apple Silicon Mac 的 Linux 虚拟机与 2 核 Xeon 上的实测范围。每个实验都可以单独运行：`python -m rl_algorithms_lab.experiments.<文件名去掉 .png>`（损失解剖为 `loss_anatomy`）；不带名字则 8 个依次运行。

9.1–9.8 每节按"设置 → 图中看什么 → 结果 → 原理 → 小结"组织；9.9 把各实验放在一起，按算法原理归纳不同算法之间的对比结论。

### 9.1 多臂老虎机：探索与利用

![多臂老虎机：五种探索策略的平均奖励与最优动作比例](figures/bandit_exploration.png)

**设置**：Sutton & Barto 的 10 臂测试平台。每个臂的真实价值 q\*(a) ~ N(0, 1)，每拉一次得到 q\*(a) + N(0, 1) 的奖励；2000 个随机生成的老虎机 × 1000 步取平均。比较五种策略：纯贪心、ε = 0.01 和 ε = 0.1 的 ε-greedy（三者都用样本均值估计 Q），初值 Q0 = 5 的乐观纯贪心（常数步长 α = 0.1），以及 UCB（c = 2）。

**图中看什么**：左图是每一步的平均奖励，右图是选中最优臂的比例。

**结果**（最后 100 步的平均）：

| 策略 | 平均奖励 | 最优动作比例 |
|---|---:|---:|
| 纯贪心 | 1.02 | 35% |
| ε = 0.01 | 1.32 | 61% |
| ε = 0.1 | 1.36 | 80% |
| 乐观初值 Q0 = 5 | 1.50 | 85% |
| UCB c = 2 | 1.49 | 85% |

**原理**：
- 纯贪心只拉当前估计最高的臂。没被拉过的臂，估计永远得不到更新，所以最初几次奖励的噪声就决定了它锁定哪个臂：约 2/3 的老虎机上，它停在了次优臂。
- ε-greedy 以概率 ε 均匀随机探索，保证每个臂都会被无限次尝试、估计最终收敛；代价是永远有比例 ε 的动作是随机的。ε = 0.1 学得快，但最优动作比例的上限只有 1 − ε + ε/10 = 91%；ε = 0.01 的上限是 99%，但探索太慢，1000 步时只有 61%。把步数加到 6000（`--runs 500 --steps 6000`），ε = 0.01 的平均奖励（1.49）就反超了 ε = 0.1（1.38）。
- 乐观初值：Q0 = 5 远高于任何臂的真实价值，每拉一次都会"失望"、估计下降，于是贪心策略会把所有臂轮流试一遍。这种探索只发生在开头，所以奖励先降后升；问题本身随时间变化时，它就不再起作用。
- UCB 每步选 argmax [Q(a) + c·√(ln t / N(a))]：被尝试得少的臂不确定性大、加成也大，探索按不确定性有针对性地进行，而不是均匀随机。第 11 步附近的尖峰来自它的机制：前 10 步每个臂恰好各试一次，第 11 步所有臂的加成相同，直接选当前最好的臂；之后加成又把它拉去试别的臂。

**小结**：有方向的探索（按不确定性，如 UCB、乐观初值）优于均匀随机的探索；ε 的大小是"前期学得快"与"渐近表现好"之间的取舍，这也是 DQN 让 ε 随训练衰减的原因。

### 9.2 MC 与 TD(0)：偏差与方差

![随机游走上 TD(0) 与 MC 在不同步长下的 RMSE 曲线](figures/mc_vs_td.png)

**设置**：Sutton & Barto 例 6.2 的 5 状态随机游走 A–E。从 C 出发，每步等概率向左或向右；从 E 右侧离开得 1，其余奖励都是 0，γ = 1，所以真实价值为 1/6、2/6、…、5/6。价值都从 0.5 开始，用常数步长更新：TD(0) 取 α = 0.05 / 0.1 / 0.15，MC 取 α = 0.01 … 0.04；100 次运行 × 100 回合取平均。TD 更新直接调用 `algorithms/td.py::td_update`。

**图中看什么**：5 个状态的价值估计与真值之间的 RMSE（100 次运行平均）随回合数的变化；实线是 TD(0)，虚线是 MC。

**结果**（第 100 回合）：TD(0) 在 α = 0.05 / 0.1 / 0.15 下分别为 0.033 / 0.055 / 0.071；MC 在 α = 0.01 / 0.02 / 0.03 / 0.04 下分别为 0.094 / 0.077 / 0.088 / 0.102。α = 0.15 的 TD 在第 20 回合附近就降到约 0.055，随后回升并停在 0.07 左右。

**原理**：
- MC 的目标是完整回报 G_t。它是 V(s) 的无偏估计，但包含从当前状态到回合结束的全部随机性，方差大，所以只能用小步长，学得慢。
- TD(0) 的目标是 r + γV(s')。它用到了还不准的 V(s')，因此有偏；但只含一步的随机性，方差小。偏差会随 V 变准而缩小，所以在这个问题上，TD 在每个步长下都比 MC 快。
- 常数步长让估计成为近期目标的指数加权平均，有效样本数约为 2/α，噪声永远不会被完全平均掉：α 越大，前期越快，最后的噪声平台越高。α = 0.15 先降后升，是因为初始值是确定的（方差为 0）：前期"初始值带来的误差"下降得比"常数步长带来的方差"积累得快，RMSE 会短暂低于最终的噪声平台，之后再回到平台上。
- 想同时又快又准，可以让 α 随时间减小（满足 Robbins–Monro 条件 Σα = ∞、Σα² < ∞），代价是目标变化时跟得更慢。

**小结**：bootstrap 用一点偏差换来大幅降低的方差。GAE 的 λ 正是在两者之间插值：λ = 0 是 TD，λ = 1 是 MC；本工程的 PPO / TRPO 用 λ = 0.95。

### 9.3 悬崖行走：SARSA 与 Q-learning

![悬崖行走：三种算法的在线回报与学到的贪心路径](figures/cliff_sarsa_vs_q.png)

**设置**：Sutton & Barto 例 6.6。4×12 网格，起点在左下角、终点在右下角，底边中间是悬崖：走进去得 −100 并被送回起点，其余每步 −1。三种算法共用 ε = 0.1（不衰减）的 ε-greedy 行为策略、α = 0.5、γ = 1，50 次运行 × 500 回合；它们唯一的区别是 TD 目标里如何处理下一个动作。SARSA 与 Q-learning 直接调用 `algorithms/sarsa.py`、`algorithms/q_learning.py` 中的更新函数。

**图中看什么**：左图是训练时每回合的总奖励，即包含探索动作的在线回报（50 次运行平均后再做 10 回合滑动平均）；右图是训练结束后每个状态取 argmax Q 得到的贪心路径，红色是悬崖。

**结果**：

| 算法 | TD 目标 | 贪心路径 | 最后 100 回合的在线回报 |
|---|---|---:|---:|
| SARSA | r + γQ(s', a')，a' 是实际采样的下一个动作 | 19 步，离悬崖最远 | −26.7 |
| Expected SARSA | r + γ·E_{a'~π}[Q(s', a')] | 15 步，离悬崖一格 | −21.1 |
| Q-learning | r + γ·max_a' Q(s', a') | 13 步，贴着悬崖 | −50.8 |

**原理**：
- Q-learning 的目标取 max，学的是贪心策略的价值 Q\*（off-policy：被评估的策略与实际执行的策略不同）。按 Q\* 行动，最好的路线就是贴着悬崖走，所以它学到了 13 步的最短路。但训练时执行的是 ε-greedy：沿着悬崖边走时，每一步都有 ε/4 = 2.5% 的概率随机选到"向下"而掉崖，在线回报因此最差。
- SARSA 的目标用实际采样的 a'，学的是 ε-greedy 行为策略自身的价值 Q^π（on-policy）。"自己会以 10% 的概率乱走"被算进了价值，靠近悬崖的状态价值低，于是学到远离悬崖的路线，在线回报更好。
- Expected SARSA 学的价值与 SARSA 相同，但把对 a' 的采样换成了按策略求期望，去掉了这部分方差。α = 0.5 这样的大步长下，SARSA 的目标噪声让路线抖动（本次绕到了最上面一行），Expected SARSA 更稳定，在线回报最好；Sutton & Barto 图 6.3 显示，步长越大，Expected SARSA 的优势越明显。
- 让 ε 线性衰减到 0（`--decay`），探索的风险随之消失：Q-learning 最后 100 回合的在线回报升到 −15.6，反超 SARSA（−17.7）；Expected SARSA 为 −15.3。SARSA 的路线缩短到 17 步，但 500 回合内还没收敛到最短路。

**小结**：on-policy 方法学"按我现在的方式行动有多好"，训练期更安全；off-policy 方法学"按最优方式行动有多好"，最终策略更好，还能复用任意策略产生的数据（DQN 的经验回放就依赖这一点），但训练期的表现可能很差。

### 9.4 最大化偏差与 Double Q-learning

![Q-learning 与 Double Q-learning 在状态 A 向左的比例](figures/maximization_bias.png)

**设置**：Sutton & Barto 例 6.7。状态 A 有两个动作：向右直接结束，奖励 0；向左进入状态 B，奖励 0。B 有 10 个动作，每个都直接结束，奖励 ~ N(−0.1, 1)。所以向左的真实期望是 −0.1，最优策略是一直向右；在 ε = 0.1 的 ε-greedy 下，最优比例是 ε/2 = 5%（随机动作有一半是向左）。α = 0.1、γ = 1，2000 次运行 × 300 回合。

**图中看什么**：每回合在 A 选择"向左"的比例（2000 次运行平均），虚线是 5%。

**结果**：Q-learning 前 20 回合平均有 80% 向左，峰值超过 90%，最后 50 回合仍有 12.5%；Double Q-learning 前 20 回合为 44%，最后 50 回合为 6.7%，接近 5%。

**原理**：
- Q-learning 的目标 r + γ·max_b Q(B, b) 用同一组有噪声的估计，既"选"动作又"评"价值。即使每个 Q(B, b) 都是无偏的，它们的最大值也会高估：E[max_b Q(B, b)] ≥ max_b E[Q(B, b)] = −0.1。早期大部分 Q(B, b) 还是初始值 0，试过的几个也只有一两个样本，10 个里最大的那个几乎总是 ≥ 0，明显高于 −0.1，于是 Q(A, 左) 被高估，贪心策略持续向左。样本变多、噪声变小后，偏差才慢慢消失。
- Double Q-learning 维护两张表，每次随机更新其中一张：用表 1 选动作 b\* = argmax_b Q1(B, b)，用表 2 给它估值 Q2(B, b\*)。两张表的噪声相互独立，"选到运气好的动作"不会再让估值偏高，偏差随之消失。代价是每张表只用到一半的数据。
- 函数近似会让问题更严重：DQN 的 max 作用在神经网络的输出上，误差更大、彼此相关，还会经由 bootstrap 一步步传播。Double DQN（本工程的 `--double-dqn`）用在线网络选动作、目标网络估值，是同一个思路；TD3 取两个 critic 中较小的值，也是为了对抗同一种高估。

**小结**：只要目标里出现"对带噪估计取 max"，就会系统性地高估；解决办法是把"选择"和"评估"拆开，交给两组独立的估计。

### 9.5 策略梯度的 baseline：从方差到 RLOO / GRPO

![不同 baseline 下选到最优臂的概率，奖励偏移 0 与 10](figures/pg_baseline_variance.png)

**设置**：5 臂老虎机，奖励 = offset + μ_a + N(0, 1)，μ = (0, 0.2, 0.4, 0.6, 1.0)；策略是 softmax(θ)，每次用 8 个样本估计梯度，学习率 0.1。第一部分固定 θ，比较各估计器与真实梯度之间的均方误差；第二部分从 θ = 0 开始训练 300 次，100 次运行取平均。各估计器给样本 i 的权重 w_i：
- 无 baseline（原始 REINFORCE）：w_i = r_i；
- RLOO：w_i = r_i − 其余 7 个样本奖励的平均；
- GRPO 式：w_i = (r_i − 组内均值) / 组内标准差；
- oracle V（只用于第一部分）：w_i = r_i − V^π，V^π 是当前策略的真实期望奖励。

**图中看什么**：选中最优臂（μ = 1.0）的概率随更新次数的变化；左图 offset = 0，右图 offset = 10。

**结果**：梯度估计与真实梯度的均方误差（越小越好）：

| offset | 无 baseline | RLOO | oracle V |
|---:|---:|---:|---:|
| 0 | 0.121 | 0.122 | 0.106 |
| 5 | 2.94 | 0.120 | 0.106 |
| 20 | 40.8 | 0.120 | 0.106 |

300 次更新后选中最优臂的概率：offset = 0 时，无 baseline / RLOO / GRPO 式分别为 0.92 / 0.92 / 0.89；offset = 10 时为 0.48 / 0.92 / 0.89。

**原理**：
- 得分函数的期望为 0：E_a[∇log π(a)] = Σ_a ∇π(a) = ∇1 = 0。所以从奖励里减去任何不依赖当前动作 a 的 b，梯度的期望都不变（无偏），改变的只是方差。
- 不减 baseline 时，offset 贡献了 offset·∇log π(a) 这一项：期望为 0，方差却近似与 offset² 成正比（offset 从 5 到 20，均方误差从 2.9 涨到 40.8）。梯度方向被噪声淹没，offset = 10 时 300 次更新只学到 0.48。
- RLOO 的 baseline 是其余样本奖励的平均，与样本 i 自己的动作无关，因此仍然无偏；offset 同时出现在 r_i 和 baseline 里，被完全抵消，均方误差与 offset 无关（0.12）。它只比用真实 V^π 的 oracle 略差（0.12 vs 0.106）：用 7 个样本的均值近似 V^π，多了一点方差。
- GRPO 式的权重对奖励的平移和缩放都不变，不需要调奖励尺度。但组内均值包含样本 i 自己，相当于把 RLOO 的权重乘以 (K − 1)/K = 7/8；再除以组内标准差，有效步长比 RLOO 小一些，所以同样的学习率下略慢（0.89 vs 0.92）。除以标准差还会引入偏差：奖励几乎相同的组里，很小的差异也会被放大成和其他组一样大的信号。
- PPO / TRPO 用 critic 学 V(s) 当 baseline，相当于 oracle V 的可学习版本。在 LLM 里 critic 要给每个 token 估值，奖励又只在末尾给出，很难学准；这正是 RLOO / GRPO 用"同一个 prompt 的多条回答"代替 critic 的动机。

**小结**：baseline 不改变梯度的期望，只降低方差。奖励存在共同偏移时（例如 0/1 奖励而模型已有 90% 的正确率），有没有 baseline 决定的是"能不能学"，而不只是"学得快不快"。

### 9.6 PPO-Clip 目标与 KL 估计器

![PPO-Clip 目标随 ratio 的变化、三种 KL 估计器、k1 与 k3 的样本分布](figures/ppo_clip_and_kl.png)

**设置**：不训练，只画函数并做一次采样。左图取 ε = 0.2。右图的 π 是 50 个动作上从 Dirichlet(0.5) 随机抽出的分布，参考分布 π_ref 把 π 的每个概率乘以 exp(N(0, 0.4²)) 后归一化；从 π 中采 10 万个样本。

**图中看什么**：左图是单个样本的 PPO-Clip 目标随概率比 ratio = π_new/π_old 的变化（实线），虚线是不裁剪的 ratio·A；中图是三种 KL 估计量作为 x = log π_ref(a) − log π(a) 的函数；右图是从 π 采样时 k1 与 k3 逐样本取值的分布。

**结果**：真实 KL(π‖π_ref) = 0.059。k1 的样本均值 0.061、标准差 0.361，有大量负值；k3 的样本均值 0.059、标准差 0.084，全部 ≥ 0。

**原理**：
- PPO-Clip 的目标 min(ρA, clip(ρ, 1 − ε, 1 + ε)·A) 是不裁剪目标 ρA 的一个悲观下界。A > 0 时，ρ 超过 1 + ε 后目标变平、梯度为 0，不再继续提高这个动作的概率；但 ρ < 1 − ε 时 min 取的是未裁剪的 ρA，梯度仍在，往坏方向走了会被拉回来。A < 0 时对称。所以 clip 只去掉"让目标继续变好"的激励，不阻止纠错。
- 这个限制是逐样本（在 LLM 中是逐 token）的，并不直接约束策略整体的 KL：一个样本被裁剪后不再产生梯度，但其他样本的更新仍会通过共享参数改变它的概率。9.7 中 PPO 的 KL 会超过 δ，原因就在这里。
- 三种 KL 估计（样本来自 π，记 r = π_ref/π = eˣ）：k1 = −x = log π − log π_ref 就是 KL 的定义，无偏，但可正可负、方差大；k2 = x²/2 永远非负、方差小，但有偏，只在两个分布很接近时近似 KL；k3 = (r − 1) − log r 在 k1 上加了一个期望为 0 的控制变量 r − 1（E_π[r] = Σ π·π_ref/π = 1），所以仍然无偏，又因为 eˣ ≥ 1 + x 而永远非负，方差小得多。
- 两个分布差得远时，k3 中的 eˣ 项会出现很大的值（可试 `--spread 1.0`），优势随之缩小，所以实践中会对它截断，例如 verl 的 `low_var_kl` 把 k3 限制在 [−10, 10]。GRPO 在损失里加 β·KL 时用的就是 k3，本工程 `llm_rl/` 的默认 `kl_type` 也是 k3。

**小结**：clip 和 k3 都是针对采样估计的工程折中：前者限制单个样本对更新的推动，后者给 KL 惩罚提供一个非负、低方差的无偏估计。

### 9.7 TRPO 与 PPO

![老虎机上的参数化不变性与每步 KL；CartPole 上的训练回报与每次更新的真实 KL](figures/trpo_vs_ppo.png)

**设置**：
- 前两张子图：3 臂老虎机，各臂期望奖励为 (0.8, 0, 1.0)，使用精确梯度（没有采样噪声）。初始 θ = (4, 0, 0)，π ≈ (0.96, 0.02, 0.02)，即几乎只选次优臂。logits 用 z = c·θ 参数化（c = 0.5 / 1 / 2）；普通策略梯度的学习率固定为 1，TRPO 的信任域 δ = 0.01。
- 后两张子图：CartPole（纯 numpy 实现，动力学与 gymnasium CartPole-v1 逐位一致），3 个种子 × 6 万步，每批 rollout 1024 步。TRPO 每批做一次约束更新（共轭梯度 10 步、阻尼 0.1、回溯线搜索）；PPO 取 ε = 0.2，每批数据做 10 轮或 40 轮 minibatch（64）Adam。两者的 critic、GAE（γ = 0.99、λ = 0.95）、网络结构和初始化完全相同，只有策略更新这一步不同。

**图中看什么**：① π(最优臂) 随迭代的变化；② 每步更新前后的 KL(π_old‖π_new)（对数坐标）；③ CartPole 训练回报（最近 20 回合平均，3 个种子的均值 ± 标准差）；④ 每次更新后在该批数据上算出的真实 KL（中位数，阴影是种子间的最小–最大值），虚线是 δ = 0.01。

**结果**：
- 老虎机：π(最优臂) 首次达到 0.9 所需的迭代数，普通策略梯度在 c = 0.5 和 1 时 150 步内都没达到，c = 2 时为 95 步；TRPO 三种参数化都是 19 步，曲线完全重合。普通策略梯度每步的 KL 从 10⁻⁸ 量级到 0.02 不等，取决于参数化和所处的位置；TRPO 每步都在 δ 附近。
- CartPole：

| 算法 | 训练回报达到 475 的步数（中位） | 每次更新 KL 中位 / 最大 | KL > δ 的更新 | 耗时 / 种子 |
|---|---:|---:|---:|---:|
| TRPO（δ = 0.01） | 40k（3/3） | 0.0076 / 0.0099 | 0% | 6.1 s |
| PPO（10 轮） | 56k（2/3） | 0.0039 / 0.0229 | 3% | 8.1 s |
| PPO（40 轮） | 18k（3/3） | 0.0054 / 0.0173 | 17% | 22.2 s |

三者最终的贪心评估都是满分 500；TRPO 的线搜索在 99% 的更新中直接接受了满步长。

**原理**：
- 普通策略梯度 θ ← θ + α∇_θJ 在欧氏参数空间里走最陡的方向，"一步走多远"取决于参数化：z = cθ 时 ∇_θJ = c∇_zJ，在 z 空间里实际移动 c²α∇_zJ，三种参数化的速度相差 c² 倍。另外，softmax 在 π(最优臂) ≈ 0.02 时梯度也与 0.02 成正比，几乎为 0，形成长长的平台。
- 自然梯度在 KL 度量下找最陡方向：max gᵀΔ s.t. ½ΔᵀFΔ ≤ δ，解是 Δ = √(2δ / gᵀF⁻¹g)·F⁻¹g，其中 F 是 Fisher 信息矩阵（KL 的二阶近似）。F⁻¹g 不随参数化改变，所以三条曲线完全重合；在平台上 g 很小，F 也同样小，F⁻¹g 把步长"放大"回来，每一步都移动固定的 KL，19 步就离开了平台。
- TRPO 用共轭梯度求 F⁻¹g（只需要 Fisher-向量积，不显式构造 F），再用线搜索确认"KL ≤ δ 且替代目标确实变好"，所以 KL 是硬约束。代价是每批数据只更新一次策略，还要额外的二阶计算。
- PPO 用一阶 Adam 在同一批数据上做多轮更新，靠 clip 软性地限制每个样本的概率比。轮数越多，数据利用得越充分（40 轮时 18k 步就达到 475），但策略离采样时的策略也越远，KL 越界越频繁（17%）。10 轮时，每次更新移动的 KL（中位 0.0039）只有 TRPO（0.0076）的一半左右，样本效率反而不如 TRPO：在保证稳定的前提下，每次更新实际移动的距离决定了学习速度。
- 实践中 PPO 用得更多：它只需要一阶梯度，容易与大模型、Adam、混合精度和分布式训练结合，而 Fisher-向量积和共轭梯度在数十亿参数上代价很高。LLM 的 RL（PPO、GRPO）沿用的都是 PPO 的 clip 目标，再用 KL 惩罚或 KL 监控补上"信任域"。

**小结**：TRPO 用二阶信息保证每一步在分布空间里走多远；PPO 用一阶近似加裁剪换取简单和数据复用。两者约束的对象不同：TRPO 约束策略分布整体的 KL，PPO 只限制单个样本的概率比。

### 9.8 损失解剖：每种算法损失的每一项

**设置**：每行一个算法：第一列是训练回报，后面每列是损失的一个组成部分。表格算法直接调用工程中的 `tabular_train.train`（FrozenLake 4×4、不打滑、15000 回合，ε 在前 80% 的回合里从 1 线性降到 0.05）；CartPole 上的 DQN / REINFORCE 是与 torch 版结构、超参一致的 numpy 实现，PPO / TRPO 与 9.7 的种子 0 相同（6 万步）；llm_rl 直接调用 `llm_rl.train.train`（DigitSum 可验证奖励任务，200 步）。各算法的损失公式和 `train_updates.csv` 列名见第 6 节"损失的各个组成部分"；预测题、完整参考表和自测题见 LEARNING_PATH.md 的"横向复盘：损失解剖"。

**表格算法**

![表格算法的损失组成：DP、MC、TD(0)、SARSA、Q-learning](figures/loss_anatomy_tabular.png)

- **结果**：DP 的 Bellman 残差前 6 次迭代依次为 γ^(k−1)（1 → 0.951），第 7 次直接为 0。MC 的 ½(G−Q)² 先升后降，在成功率约 0.4 时最大；估计 Q 一直落后于目标 G（0.76 对 0.95）。TD(0) 评估随机策略，½δ² 不归零，RMSE 降到约 0.02 后来回抖动。SARSA 的误差先升后降但始终大于 0；只有 Q-learning 精确降到 0（1e-28 是浮点误差）。
- **原理**：DP 用已知模型做全宽度备份，没有采样噪声；在确定性的最短路问题里，第 k 次迭代恰好把"k 步内能到终点"的信息传播出去，起点离终点 6 步，所以第 7 次就精确收敛。其余四种算法的损失都是 ½(目标 − 估计)²，区别全在目标：MC 用完整回报，"到达 / 没到达"的方差 ∝ p(1−p)，样本均值又记着早期差策略的回报；TD(0) 和 SARSA 的目标里含有随机的下一状态或下一动作，收敛后也只有 E[δ] = 0；Q-learning 的 max 目标在确定性环境中到达 Q\* 后，每次更新的 δ 都精确为 0。

**CartPole 上的神经网络算法**

![DQN、REINFORCE、PPO、TRPO 的损失组成](figures/loss_anatomy_cartpole.png)

- **结果**：DQN 的 Huber 损失从 0.07 涨到 0.59，回归目标 y 从约 3 涨到约 47，训练回报冲到约 130 后回落，6 万步内还没学稳。REINFORCE 的损失从 191 涨到 2878，梯度范数在 20–930 之间。PPO 的总损失几乎全是价值项（训练初期 35.6 里占 35.65），策略项和熵项都只有 −0.01 量级。TRPO 实际的替代目标提升与一阶预测几乎重合，KL 始终 ≤ 0.01。
- **原理**：DQN 是对 bootstrap 目标 y = r + γ·max Q_target(s') 的回归，y 本身随 Q 增长（移动目标），损失的尺度跟着 y 走，变大并不代表学坏；目标网络控制目标移动的速度，Huber 损失限制单个大误差的梯度。REINFORCE 的"损失"−Σ γᵗ·log π·G 不是误差，而是一个梯度等于策略梯度的替代函数，数值随回报变大而变大；它的高方差体现在梯度范数上，每一步都被裁剪到 1。PPO 的价值项与策略项尺度相差几个数量级，合成一个总损失后由价值项主导；而 critic 损失趋于 0 只说明它与自身的 bootstrap 目标一致——策略稳定撑满 500 步后，所有状态的价值都约为 1/(1−γ) = 100，回归目标几乎是常数。

**llm_rl**

![llm_rl 中 REINFORCE、RLOO、GRPO、PPO 的损失组成](figures/loss_anatomy_llm.png)

- **结果**：无 baseline 的 REINFORCE 策略项收敛到 −0.98；RLOO / GRPO 的策略项始终约为 0；GRPO 后期 KL 项（0.013）超过策略项，总损失由负转正；PPO 奖励中的 −β·KL 从 −0.006 变到 −0.049，critic 损失先升后降；四种算法的熵都从约 1.35 降到 0.2–0.4。
- **原理**：REINFORCE 的优势就是奖励本身，ρ ≈ 1 时策略项 ≈ −平均奖励，也就是负的正确率。RLOO / GRPO 的优势在组内中心化，策略项的数值天然 ≈ 0，但梯度并不为 0。KL 项随策略离开参考模型而增大，所以 GRPO 总损失变大不代表策略变差。PPO 把 KL 惩罚放进每个 token 的奖励，由 critic 和 GAE 分配到各个 token，而 GRPO / RLOO / REINFORCE 把 KL（k3）直接加在损失上。熵持续下降是熵塌缩：回答越来越确定，组内多样性随之减少。

**小结**：不同算法的损失不能直接比较，同一算法损失的大小也不代表学得好坏。价值方法要把 TD 误差放在目标的尺度下看，并且盯住回报；策略梯度类方法要看回报、KL、熵、clip 比例和梯度范数，而不是总损失。

### 9.9 算法对比结论

把八个实验放在一起，可以沿下面几条轴比较本工程的算法。每条结论后的括号是支撑它的实验。

**1. 有模型 vs 无模型：DP 与采样方法**
- DP 知道转移概率，用全宽度的 Bellman 备份精确计算期望，没有采样噪声：FrozenLake 上 7 次迭代精确收敛（9.8）。代价是必须有模型，而且每次迭代要遍历全部状态和动作。
- MC、TD、SARSA、Q-learning 不需要模型，用采样到的转移代替期望，代价是采样噪声：它们的误差曲线都带随机性和噪声平台（9.2、9.8）。它们的价值在于模型未知或状态空间太大时依然可用。

**2. MC vs TD：要不要 bootstrap**
- MC 用完整回报：无偏、高方差，要等回合结束才能更新；TD 用 r + γV(s')：有偏、低方差，每一步都能更新。随机游走上 TD 在每个步长下都更快（9.2）；FrozenLake 上 MC 的估计落后于目标，因为样本均值记着早期策略的回报（9.8）。
- 两者是同一谱系的两端，n 步回报、TD(λ) 和 GAE(λ) 位于中间。PPO / TRPO 取 λ = 0.95，偏向 MC 一侧，保留少量 bootstrap 来控制方差。

**3. on-policy vs off-policy**
- SARSA / Expected SARSA 学行为策略自身的价值，训练期更安全；Q-learning 学贪心策略的价值，最终策略更好，训练期的表现却更差（悬崖上最后 100 回合的在线回报为 −26.7 / −21.1 对 −50.8，9.3）。离策略算法的训练曲线反映的是行为策略：FrozenLake 上 Q-learning 的贪心策略在第 5 千步就已经最优，训练成功率却要到第 7.9 万步才达到 0.9（见 LEARNING_PATH"横向复盘"）。
- off-policy 的好处是能复用旧数据，DQN 的经验回放只有在离策略学习下才成立。REINFORCE、PPO、TRPO 是 on-policy，每次更新都需要新数据；PPO 在同一批数据上做多轮更新，是在"近似 on-policy"的前提下尽量复用数据，代价就是 9.7 中的 KL 越界。

**4. max 带来的过估计：Q-learning vs Double Q-learning**
- Q-learning / DQN 的目标里有 max，噪声会被系统性地挑成高估（9.4：早期 80%–90% 的回合走向错误的一侧）。Double Q-learning / Double DQN 把选择和评估拆开，偏差随之消失。
- 凡是从带噪估计中取 argmax 来构造策略的控制算法（包括 SARSA）都会受这种偏差影响，只是 Q-learning 的目标直接用 max，表现得最明显。奖励噪声越大、动作越多，偏差越严重；悬崖和 FrozenLake 的奖励是确定的，所以那里看不出来。

**5. 价值方法 vs 策略梯度 vs actor-critic**
- 价值方法（DQN）先学 Q 再取 argmax：离策略、能复用数据，但只适用于离散动作；损失是对移动目标的回归，大小随 Q 的尺度变化（9.8）。它在 6 万步内还没学稳（9.8 中训练回报冲到约 130 后回落；第 7 节 torch 版的评估回报为 95.9）。
- 纯策略梯度（REINFORCE）直接优化策略，无偏但方差极大：梯度范数 20–930，每一步都要裁剪（9.8）；奖励有共同偏移时几乎学不动（9.5）。
- actor-critic（PPO / TRPO）用 critic 学 V(s) 作 baseline、用 GAE 平衡偏差与方差，再用信任域限制每步的变化：CartPole 上三种设置的最终贪心评估都是满分 500（9.7）。代价是多一个要训练的网络，而且 critic 损失本身说明不了 critic 是否准确（9.8）。

**6. 方差从哪里来、怎么降**
- 来源：采样的动作、随机的转移与奖励、轨迹的长度（9.2、9.5、9.8）。
- 手段与代价：baseline（RLOO、组均值、critic）不改变期望、只降方差（9.5）；bootstrap / GAE 用偏差换方差（9.2）；Expected SARSA 对下一个动作求期望而不是采样（9.3）；GRPO 的标准差归一化对奖励尺度不变，但引入偏差并改变有效步长（9.5）；k3 用控制变量降低 KL 估计的方差（9.6）。梯度裁剪不是降方差的手段：它限制单步更新的最大幅度，代价是被裁剪时梯度有偏（9.8）。

**7. 每一步走多远：普通策略梯度、TRPO、PPO**
- 普通策略梯度的步长依赖参数化，在平台上几乎不动，在陡峭处又可能走过头（9.7：每步 KL 从 10⁻⁸ 量级到 0.02）。
- TRPO 在分布空间里度量步长：每步 KL ≤ δ，对参数化不变，并有线搜索兜底（9.7）。
- PPO 用 clip 近似信任域：实现简单、能复用数据，但 KL 只受到间接控制，轮数越多越容易越界（9.6、9.7）。LLM 的 RL 通常再加显式的 KL 惩罚或监控 KL 来补足。

**8. 探索**
- 老虎机和表格问题：按不确定性探索（UCB、乐观初值）优于均匀随机（ε-greedy）（9.1）；ε 的大小是快与好的取舍，固定的 ε 还会让在线表现一直打折扣（9.3）。
- 深度 RL：DQN 让 ε 随训练衰减；PPO / TRPO 的随机策略本身就在探索，熵正则防止它过早变成确定性策略。
- LLM：采样温度和同一 prompt 的多条回答提供探索；熵塌缩（9.8：熵从约 1.35 降到 0.2–0.4）会让组内回答趋同、零优势的组变多，学习信号随之变少。

**9. LLM 后训练中的四种算法**

| | REINFORCE | RLOO | GRPO | PPO |
|---|---|---|---|---|
| baseline | 无 | 同组其余回答的平均奖励 | 组内均值，再除以组内标准差 | critic 估计的每个 token 的 V(s) |
| 偏差 / 方差 | 无偏，方差最大 | 无偏，方差小 | 有偏（标准差归一化），对奖励尺度不变 | 有偏（来自 critic 的误差），方差小 |
| KL 惩罚放在哪里 | 损失（k3） | 损失（k3） | 损失（k3） | 每个 token 的奖励 |
| 额外开销 | 无 | 每个 prompt 采样多条回答 | 每个 prompt 采样多条回答 | 训练一个 critic（真实 LLM 中通常与策略同规模） |
| 本工程中的现象（9.8） | 策略项 ≈ −正确率 | 策略项 ≈ 0 | 策略项 ≈ 0，后期 KL 项主导总损失 | critic 损失先升后降，奖励中的 KL 惩罚逐步增大 |

**10. 总览**

| 算法 | 类别 | on / off-policy | 更新目标 | 偏差 / 方差 | 本工程中的关键现象 |
|---|---|---|---|---|---|
| DP | 有模型规划 | — | 全宽度 Bellman 备份 | 没有采样误差 | 7 次迭代精确收敛（9.8） |
| MC | 无模型预测 / 控制 | on | 完整回报 G | 无偏、高方差 | 随机游走上最慢（9.2）；估计落后于 G（9.8） |
| TD(0) | 无模型预测 | on | r + γV(s') | 有偏、低方差 | 收敛最快，但常数步长有噪声平台（9.2、9.8） |
| SARSA | 表格控制 | on | r + γQ(s', a') | 目标含采样的 a' | 远离悬崖的安全路线（9.3） |
| Expected SARSA | 表格控制 | on | r + γ·E_π[Q(s', ·)] | 方差低于 SARSA | 悬崖上在线回报最好（9.3） |
| Q-learning | 表格控制 | off | r + γ·max Q(s', ·) | max 导致高估 | 最短路但训练期常掉崖（9.3）；过估计（9.4）；TD 误差可精确为 0（9.8） |
| Double Q-learning | 表格控制 | off | 选择与评估解耦 | 消除高估 | 接近最优的 5%（9.4） |
| DQN | 价值方法 + 函数近似 | off（经验回放） | Huber(Q − y)，目标网络 | 移动目标 | 损失随 Q 增长，6 万步内未学稳（9.8） |
| REINFORCE | 策略梯度 | on | −log π·(G − b) | 无偏、方差最大 | 奖励偏移下学不动（9.5）；梯度范数 20–930（9.8） |
| PPO | actor-critic | on（同批多轮） | clip 替代目标 + 价值 + 熵 | GAE 平衡偏差与方差 | 轮数多则学得快，但 KL 越界（9.7） |
| TRPO | actor-critic | on | KL ≤ δ 的自然梯度步 | GAE 平衡偏差与方差 | KL 硬约束，对参数化不变（9.7） |

**11. 总结**
1. 所有算法都在同一组取舍里选位置：偏差 vs 方差、学得快 vs 学得稳、复用数据 vs 分布偏移。
2. 目标决定算法：Bellman 期望、完整回报、bootstrap、max、按策略求期望、优势加权的对数概率——换一个目标，就是换一个算法。
3. 方差是采样方法的头号敌人；baseline、bootstrap、求期望、信任域，都是在降低方差或限制它的后果。
4. 训练时看到的曲线不一定是你关心的量：离策略算法的训练回报来自行为策略，损失的大小随目标尺度变化，critic 损失只反映自洽程度。
5. 这些结论在 LLM 后训练里依然成立：GRPO / RLOO 是 baseline 的选择，PPO 的 clip 和 KL 惩罚是信任域的近似，熵塌缩是探索问题。

## 10. Bug Hunt：从训练曲线找 bug

`bug_hunt/` 里是一组能跑、但各有一个 bug 的算法实现。练习方式是先只看症状图（训练回报、各项损失、KL、clip 比例、价值估计等）写下初步诊断，再用内部视图看算法里面每个样本的量（概率比的分布、每一轮之后的 KL、critic 的估值和目标对照真实回报等）确认或推翻它，最后到代码里定位并修复；`check` 只回答修好了没有，不给提示。第 1 轮是 PPO 的 3 个 case，只依赖 numpy + matplotlib。规则、指标与内部视图的说明、诊断模板和后续轮次见 [`bug_hunt/README.md`](bug_hunt/README.md)。

```bash
python -m rl_algorithms_lab.bug_hunt              # 列出 case
python -m rl_algorithms_lab.bug_hunt check 1      # 检查 case 1 是否修好
python -m rl_algorithms_lab.bug_hunt symptoms 1   # 用当前代码重新画症状图
python -m rl_algorithms_lab.bug_hunt inspect 1    # 看算法内部
```

## 11. 每个算法卡在哪：失败曲线

第 9 节的图回答"这个算法是怎么工作的"，这一节的图回答"它在哪里不工作，下一个算法为什么要改"。九种算法各有一列：先让它在自己的弱点上实际跑到失败，再画出下一个算法改动之后的结果。

```bash
python -m rl_algorithms_lab.experiments.failure_modes                  # 三张图，约 4 分钟（2 核 Xeon 2.1 GHz）
python -m rl_algorithms_lab.experiments.failure_modes --only tabular   # 只画 DP / MC / TD(0)，约 30 秒
python -m rl_algorithms_lab.experiments.failure_modes --only control   # 只画 SARSA / Q-learning / DQN，约 1 分钟
python -m rl_algorithms_lab.experiments.failure_modes --only policy    # 只画 REINFORCE / Actor-Critic / PPO，约 2.5 分钟
```

只依赖 numpy + matplotlib；因为耗时较长，它不在 `python -m rl_algorithms_lab.experiments` 的默认列表里，需要单独运行（Apple Silicon 上三张图合计约 2 分钟）。图片写到 `runs/experiments/`，`figures/` 里是用默认参数生成的快照（x86_64 + numpy 2.5），下面的数字都来自这次运行打印的汇总。

在 Apple Silicon Mac 的 Linux 虚拟机（numpy 2.2.6）上重跑核对过：11.1、11.2 两张图的数字逐位相同；11.3 的具体数字不同，因为浮点误差会在策略梯度的训练中被放大（例如 A2C 步长 1e-2 有一个种子最后回落到 196，PPO 步长 3e-4 的三个种子都到了 500，减 baseline 的 REINFORCE 有两个种子最高只到 458 和 480），每一列的结论不变。

**怎么读图**：每张图 2 行 × 3 列，一列一个算法。上排是失败的样子（回报、成功率这类你关心的量），下排是同一批运行里的内部量，用来解释原因。红色和黄色是卡住的做法，蓝色是下一个算法的改法。线是各次运行的中位数，色带是最小–最大。

**建议先预测再看**：每一列先只读下面表格里的"怎么让它失败"，写下你预期红线长什么样、内部量会怎么变，再打开图对照。

| 算法 | 怎么让它失败 | 失败的样子 | 内部原因 | 下一步改了什么 |
|---|---|---|---|---|
| DP | 给它一个错的模型（以为不打滑，其实打滑） | 7 次扫描收敛，自认为成功率 1.00，真实只有 0.045 | DP 从不接触环境，残差为 0 只说明对模型自洽 | MC：从真实回合里学，中位 0.45 |
| MC | 换到回合可能很长的悬崖行走 | 2 万步只完成 1 个回合（SARSA 815 个） | 回合不结束就没有任何更新：138 次对 20000 次 | TD：每一步都更新 |
| TD(0) | 让它评估随机策略 | 成功率一直是 0.013 | V 学准了（RMSE 0.124 → 约 0.02），但没有人用它改策略 | SARSA：学 Q，边评估边改进，0.94 |
| SARSA | ε 固定为 0.1 不衰减 | 贪心路径停在 17 步，最短是 13 步 | 目标里含探索动作，Q(悬崖边, 向右) = −28，真实值 −7 | Q-learning：目标取 max，学到 13 步 |
| Q-learning | 把 CartPole 离散化成表格 | 每维 3 格停在 42–76；每维 24 格只有 25–32 | 66 万个表项只访问过 0.6%，每一项都要单独学 | DQN：用网络拟合，不用自己选格子 |
| DQN | 去掉目标网络 | 回报掉到 10，Q 估计涨到 2×10⁷（上限 100） | 目标和估计用同一组参数，互相推高 | 目标网络；但完整 DQN 的 3 个种子最后是 69–282，仍不稳 |
| REINFORCE | 每回合更新一次，不减 baseline | 5 个种子最后都在 9–37 | 回报全为正，采到什么就强化什么，熵掉到 0 | baseline → critic（Actor-Critic） |
| Actor-Critic | 与 PPO 相同的步长，每批数据只更新 1 次；或不加限制地重复用 10 轮 | 前者停在 23–29；后者冲到 414–466 后崩到 9–132 | 前者每次更新 KL 只有 5×10⁻⁶；后者中位 0.10、最大 2.7 | PPO：clip 之后可以安全地重复用 |
| PPO | 步长调大 100 倍（3e-2） | 1.6 万步内 3 个种子都崩到 9–10，再也没有恢复 | 单次更新 KL 最大 19，之后策略不再变化 | TRPO 式的硬约束；实践中是监控 KL、提前停止 |

### 11.1 DP、MC、TD(0)

![DP、MC、TD(0) 的失败曲线](figures/failure_modes_tabular.png)

**DP：模型错了，算得再准也没用**
- 设置：真实环境是打滑的 FrozenLake 4×4（实际方向在想走的方向及其左右两侧里三选一），DP 拿到的却是不打滑的模型，γ = 0.99。成功率按模型精确计算（100 步内到达终点的概率），没有采样噪声。
- 失败的样子：价值迭代 7 次扫描后 Bellman 残差为 0。按它手里的模型，学到的策略成功率是 1.00；同一个策略放进真实环境只有 0.045。用真实模型做 DP 能到 0.74。
- 原因：DP 的每一步都只查模型，从不和环境交互，所以"收敛"只说明对模型自洽，DP 内部没有任何量能告诉你模型是错的。现实中更常见的情况是根本拿不到模型，那样连第一次备份都算不出来；这里用"错的模型"把同一个缺陷画成曲线。
- 下一步（MC）：不要模型，直接在真实环境里采样完整回合，用回报的平均估计 Q。15000 回合后，5 个种子的贪心策略真实成功率为 0.30 / 0.35 / 0.45 / 0.71 / 0.71，都远高于 0.045，但各种子差别很大，也还没到 0.74：这是采样噪声的代价。

**MC：回合不结束，就一次也学不了**
- 设置：悬崖行走（与 9.3 相同，ε = 0.1 不衰减），20 次运行 × 2 万步。MC 是首次访问、样本平均；SARSA 取 α = 0.5。
- 失败的样子：SARSA 在 2 万步里完成 815 个回合（中位数，645–881）。MC 的 20 次运行全部只完成 1 个回合：第 1 个回合靠随机游走走了约 5000 步（SARSA 约 500 步），第 2 个回合到 2 万步还没结束。
- 原因：MC 只在回合结束时更新。第 1 个回合结束后，Q 表更新了 138 次，得到一个会兜圈子的贪心策略；而回合中途 Q 不变，策略也就不变，只能靠 10% 的随机动作碰运气走出去。SARSA 每走一步就更新一次（2 万步 2 万次），兜圈子的状态价值马上变低，自己就会走出来。
- 下一步（TD）：用 r + γV(s′) 代替完整回报，每一步都能更新，不需要等回合结束。MC 的另一个问题是方差大，见 9.2。

**TD(0)：只评估，不改进**
- 设置：不打滑的 FrozenLake，15000 回合，3 个种子。TD(0) 评估均匀随机策略；SARSA 用同样的 TD 更新，但学的是 Q，并按 ε-greedy 行动。
- 失败的样子：TD(0) 评估的那个策略，成功率从头到尾是 0.013；SARSA 最后 1500 回合的成功率是 0.94。
- 原因：这不是 TD(0) 学错了。下排显示它把 V 学准了（RMSE 从 0.124 降到 0.02 左右）。问题在于它学的是 V(s)：没有模型时，只有 V 推不出哪个动作更好（要往前看一步，需要转移概率），而且算法里也没有改进策略这一步。
- 下一步（SARSA）：把同样的 TD 更新用在 Q(s, a) 上，Q 直接给每个动作打分，每一步评估一点、改进一点。

### 11.2 SARSA、Q-learning、DQN

![SARSA、Q-learning、DQN 的失败曲线](figures/failure_modes_control.png)

**SARSA：探索不关，就到不了最优**
- 设置：悬崖行走，ε = 0.1 不衰减，α = 0.5，30 次运行 × 500 回合；每 10 回合取出贪心策略走一遍。
- 失败的样子：第 70 回合起，Q-learning 的 30 次运行贪心策略全部是 13 步的最短路；SARSA 的停在 17 步（中位数），而且最后 100 回合里有 17% 的时刻贪心策略根本走不到终点（Q-learning 是 0%）。
- 原因：SARSA 的目标 r + γQ(s′, a′) 里，a′ 是 ε-greedy 实际选出的动作，所以它学的是"带着 10% 随机动作"这个策略的价值。下排：紧贴悬崖的格子向右走，不乱走时的真实价值是 −7，Q-learning 学到的正是 −7.0；SARSA 学到的是 −28，因为贴着悬崖走时每一步都可能随机掉下去。于是 SARSA 绕远路。
- 下一步（Q-learning）：目标换成 r + γ·max Q(s′, ·)，学的是贪心策略的价值，与怎么探索无关。代价见 9.3：训练时它照样按 ε-greedy 走，在线回报反而更差（−50.8 对 −26.7）。

**Q-learning：格子粗了分不清，细了学不过来**
- 设置：CartPole 的 4 个连续量各切成 3 / 6 / 24 格做表格 Q-learning（α = 0.1，ε 的日程与 DQN 相同），3 个种子 × 6 万步。
- 失败的样子：每维 3 格（162 个表项）最后的训练回报是 52 / 76 / 42，学到一定程度就停住；每维 24 格（66 万个表项）是 29 / 25 / 32，几乎没有离开随机水平。
- 原因：表格的每一项都要亲自访问才能学到，相邻格子之间不共享任何经验。下排：6 万步里，3 格的表访问过 52% 的表项，24 格的只访问过 0.6%。格子粗了，不同的状态被当成同一个；格子细了，数据不够分。而表项数随维度指数增长：4 维、每维 24 格已经是 66 万项。
- 下一步（DQN）：用神经网络拟合 Q(s, a)，相似的状态自动共享参数，也不用手工选范围和格数。
- 需要说明：在 CartPole 这样只有 4 维的问题上，调得合适的表格（每维 6 格：86 / 171 / 151）和这里的 DQN（101 / 69 / 282）差不多。表格的问题在于必须先选对格数，以及维度一高就完全不可行（例如图像输入）。

**DQN：没有目标网络就发散；有了也不稳**
- 设置：与实验 7 相同的 numpy 版 DQN，3 个种子 × 6 万步。"去掉目标网络"指每次更新后立刻同步目标网络（`target_interval=1`），其余不变。
- 失败的样子：去掉目标网络后，3 个种子的训练回报都掉到 10（比训练开始时随机动作的约 20 还低），训练中最高也只有 21–24。
- 原因：下排。CartPole 每步奖励 1、γ = 0.99，Q 的真实上限是 1/(1 − γ) = 100。完整 DQN 的 Q 估计停在 46–50；去掉目标网络后，开始更新不到 1000 步（第 1944 步）就超过 100，最后到 2×10⁷。目标 r + γ·max Q(s′) 用的就是正在更新的那组参数：把 Q(s, a) 往上推时，相邻状态的 Q 也被一起推高，目标随之上升，形成正反馈。目标网络把目标冻结一段时间，每一段都是普通的回归。
- 有了目标网络仍然不稳：完整 DQN 的 3 个种子最后是 101 / 69 / 282，训练中的最高是 129 / 282 / 282，冲高之后会回落。策略是 argmax Q，Q 的小变化就可能让动作整个翻转；而且它优化的是 TD 误差，不是回报。
- 下一步（策略梯度）：不经过 Q，直接对策略参数做梯度上升，参数的小变化只带来动作概率的小变化。

### 11.3 REINFORCE、Actor-Critic、PPO

![REINFORCE、Actor-Critic、PPO 的失败曲线](figures/failure_modes_policy.png)

**REINFORCE：不减 baseline，策略塌成确定性的**
- 设置：与实验 7 相同的 numpy 版 REINFORCE（学习率 3e-3，梯度范数上限 1），但每 1 个回合更新一次，5 个种子 × 6 万步。唯一的区别是权重用回报 G 本身，还是减去这一回合各步回报的平均。
- 失败的样子：不减 baseline 时，5 个种子最后的训练回报是 10 / 16 / 37 / 9 / 9。其中两个曾经冲到 344 和 402 又掉下来，两个在最初 2000 步内就塌到 10，再没起来。减去 baseline 后，5 个种子都到过 500。
- 原因：CartPole 每一步的奖励都是 +1，所以 G 永远为正，每次更新都在提高"刚才采到的动作"的概率，区别只是提高多少。一个回合的样本太少，哪个动作碰巧多采到几次，就被强化得更多，之后更容易被采到。下排：策略熵从 ln 2 ≈ 0.69 很快掉到 0，策略变成只会选一个动作；这时采不到别的动作，梯度也趋于 0，回报停在 9–10（一直往一边推，杆子 9–10 步就倒）。减去 baseline 后权重有正有负，低于平均的动作会被压低。
- 需要说明：这是把问题放大后的结果。工程默认每 8 个回合更新一次，噪声被平均掉一部分，不减 baseline 也能学（第 7 节的 453.9）。奖励的共同偏移越大、每次更新的样本越少，问题越严重（9.5）。
- 下一步（Actor-Critic）：减 baseline 之后仍然不稳（5 个种子最后是 474 / 160 / 413 / 466 / 319），因为 G 是整条轨迹的回报，方差大，还要等回合结束。于是训练一个 critic 学 V(s) 当 baseline，并用 TD / GAE 代替完整回报。

**Actor-Critic：数据只用一次学不动，随便重复用会崩**
- 设置：四条线共用 critic、GAE、网络和每批 1024 步的 rollout，3 个种子 × 6 万步，只有策略更新不同。蓝线是工程默认的 PPO（步长 3e-4，10 轮 minibatch，clip 0.2）。
- 红线（A2C：每批数据只做 1 次梯度更新，步长同为 3e-4）：最后的训练回报 23 / 29 / 24，没有学起来。6 万步只换来 59 次更新，每次更新前后策略的 KL 只有 5×10⁻⁶。
- 黄线（把同一批数据重复用 10 轮，不加任何限制）：训练中最高冲到 465 / 466 / 414，最后掉到 106 / 9 / 132。每次更新的 KL 中位 0.10、最大 2.7，82% 的更新超过 0.01。梯度是用旧策略采的数据估计的，只在旧策略附近成立；在同一批数据上走得越远，估计越不可信。
- 绿线（A2C，步长调大到 1e-2）：最后 441 / 469 / 419，可以学起来，但 13% 的更新 KL 超过 0.01。也就是说 A2C 要靠调步长才能工作，而步长再大会怎样，见下一格。
- 下一步（PPO）：clip 让"概率比已经超出 [0.8, 1.2] 且还在往有利方向走"的样本不再产生梯度，于是同一批数据可以用 10 轮：最后 500 / 343 / 491，贪心评估 3 个种子都是 500，只有 3% 的更新 KL 超过 0.01。

**PPO：clip 不是硬约束，步长过大照样崩，而且回不来**
- 设置：PPO 只改步长（3e-4、3e-3、3e-2），对照没有策略步长的 TRPO（δ = 0.01），3 个种子 × 6 万步。
- 失败的样子：步长 3e-2 时，训练回报最高到过 87 / 157 / 176；3 个种子在 8 千到 1.6 万步之间先后掉到 9–10，之后再也没有恢复，贪心评估也是 9。
- 原因：clip 只是让越界的样本不再贡献梯度，并不限制一次参数更新能把策略带多远。步长很大时，几个 minibatch 就能跳出很远：单次更新的 KL 最大到 19。策略变成确定性的之后，采到的动作总是同一个，梯度趋于 0，下排的 KL 贴底（中位数约 10⁻¹⁷），策略不再变化。
- 对照：3e-4 和 3e-3 都能学，3e-3 最快（2.8 万步起 3 个种子的训练回报都在 497–500），但 33% 的更新 KL 超过 0.01。TRPO 没有策略步长这个旋钮，每次更新的 KL 最大 0.0099，3 个种子都到 500。
- 所以实践中的 PPO 总是配着别的保险：监控近似 KL、超过阈值就提前结束这一批的更新、学习率衰减、梯度裁剪。在 LLM 里还有另一个代价：critic 通常与策略同规模，于是有了不用 critic 的 GRPO / RLOO（9.5、9.9）。

### 11.4 几点保留

- 每一列展示的是一个能稳定复现的失败，不是这个算法唯一的缺陷，也不代表它在所有设置下都会这样。超参和环境的选择是为了把缺陷放大到看得清：例如 REINFORCE 每回合更新一次、PPO 的步长调大 100 倍。
- 有两处"下一步"在 CartPole 上并不明显更好，图里如实画出来了：调好的表格 Q-learning 与 DQN 相当；步长调对的 A2C 也能学到 419–469。演进的理由在于去掉对人工选择（格数、步长）的依赖，以及换到更大的问题时原来的做法不再可行。
- 种子数不多（CartPole 3 个，REINFORCE 5 个），数字只用来说明现象的方向和量级。

## 12. GRPO 及其后继：DAPO、GSPO、GiGPO、GIPO

第 11 节停在 PPO。LLM 后训练里用得最多的是 GRPO 和它的几个后继，这一节把它们接到同一条线上：先在同一个任务上和前面的算法对比，再看 GRPO 卡在哪、每个后继改了什么，最后看每个后继自己的坑。

```bash
python -m rl_algorithms_lab.experiments.group_po                   # 三张图；2 个进程约 5 分钟（2 核 Xeon），Apple Silicon 约 2 分钟
python -m rl_algorithms_lab.experiments.group_po --only compare    # 也可以只画 compare / defects / pits 中的一张
python -m rl_algorithms_lab.experiments.group_po --workers 8       # 并行进程数，默认 min(4, CPU 核数)；结果与进程数无关
python -m rl_algorithms_lab.experiments.group_po --wandb           # 每次运行结束后把逐步指标上传到 wandb

python -m rl_algorithms_lab.llm_rl.train --algo dapo               # 单独训练某个后继：dapo / gspo / gigpo / gipo
python -m rl_algorithms_lab.llm_rl.train --algo gipo --replay 4 --wandb
```

只依赖 numpy + matplotlib（`--wandb` 需要另外安装并登录 wandb；我这边没有 wandb 环境，这条路径只用替身模块测过），不在 `python -m rl_algorithms_lab.experiments` 的默认列表里。`figures/` 里是默认参数的快照（x86_64 + numpy 2.5），下面的数字都来自这次运行打印的汇总。

在 Apple Silicon Mac 的 Linux 虚拟机（numpy 2.2.6）上重跑核对过：DigitSum 和 FrozenLake 的数字逐位相同；CartPole 回放实验的具体数字不同（例如 GIPO 在 3 万步时的中位数是 464 而不是 379，后半程掉到最低的种子是 30 和 35），结论不变：硬裁剪后半程各种子最低 425，GIPO 单次更新的 KL 中位数仍是硬裁剪的二十多倍。

**五种算法各改了什么**（都沿用 GRPO 的组内优势：同一个 prompt 采 G 条回答，优势 = (奖励 − 组内均值) / 组内标准差）：

| 算法 | 相对 GRPO 改了哪一步 | 本工程里的实现 | 没有实现的部分 |
|---|---|---|---|
| [GRPO](https://arxiv.org/abs/2402.03300) | 基准：逐 token 的 PPO 裁剪 + 对参考策略的 KL 惩罚 | `llm_rl`，ε = 0.2，β = 0.01 | — |
| [DAPO](https://arxiv.org/abs/2503.14476) | 采样：只留"有对有错"的组，不够就继续采样（动态采样）。更新：裁剪上界放宽到 1.28（Clip-Higher），按 token 取平均，去掉 KL | `--algo dapo` | 超长回答的奖励修正（这个任务里被截断的回答本来就得 0 分） |
| [GSPO](https://arxiv.org/abs/2507.18071) | 更新：重要性比值从逐 token 换成整条回答的几何平均，裁剪也按整条回答 | `--algo gspo`，裁剪范围 (0.03, 0.04) | GSPO-token 变体 |
| [GiGPO](https://arxiv.org/abs/2505.10978) | 优势：在回合级优势之外，把同组里访问过同一状态的各步归为一组，比较它们之后的折扣回报（ω = 1，γ = 0.95） | `--algo gigpo`；多步任务的版本在 `group_po.lake_run` | 按相似度分组 |
| [GIPO](https://arxiv.org/abs/2603.03955) | 更新：硬裁剪换成高斯信任权重 ω = exp(−(log ρ)² / 2σ²)，用来重复使用旧数据 | `--algo gipo --replay K`（只取代理目标）；actor-critic + 回放的版本在 `group_po.replay_run` | V-trace 修正；log ρ 的截断范围论文没给数值，这里取 [10⁻³, 10³] |

三个小环境各对应一类问题：玩具 LLM 任务 DigitSum（GRPO、DAPO、GSPO）；不打滑的 FrozenLake 当作多步智能体任务，同一起点采 8 条轨迹为一组（GiGPO）；CartPole 上每轮只采 256 步、在最近 32 批数据上更新（GIPO）。

### 12.1 同一个任务上的对比

![DigitSum 上策略梯度一族、GRPO 的后继、表格价值方法的对比](figures/group_po_compare.png)

**设置**：DigitSum，16 道题（目标和 1–16），回答最长 10 个 token，每题每步 8 条回答，150 步，5 个种子。策略梯度类都从同一个"预训练"先验出发（初始采样正确率 0.06）。"采样正确率"是按当前策略采样时答对的概率，按策略分布精确算出，没有采样噪声。右图把同一个任务当成普通的表格 MDP：状态 =（题目, 位置, 已有数字和），用工程里的 MC / SARSA / Q-learning 更新从零学起（Q 初值为 0，没有先验）。

| 算法 | 最终采样正确率（中位数） | 首次到 0.8 时用了多少条回答 | 一共采样 | 最后的熵 | KL(π‖π_ref) |
|---|---:|---:|---:|---:|---:|
| REINFORCE（无 baseline） | 0.92 | 10112 | 19200 | 0.35 | 1.13 |
| RLOO | 0.85 | 7936 | 19200 | 0.51 | 1.01 |
| PPO（逐 token 的 critic） | 0.86 | 8704 | 19200 | 0.38 | 1.18 |
| GRPO | 0.86 | 10624 | 19200 | 0.39 | 1.11 |
| DAPO | 1.00 | 17920 | 139853 | 0.05 | 1.51 |
| GSPO | 0.98 | 10624 | 19200 | 0.24 | 1.33 |
| GiGPO | 0.93 | 8192 | 19200 | 0.17 | 1.48 |
| GIPO（只取代理目标） | 0.93 | 8320 | 19200 | 0.23 | 1.30 |

表格价值方法（贪心解码的正确率）：MC 控制、Q-learning、SARSA 分别在 3360、9120、11520 条回答后 5 个种子全部到 1.00；已知模型的 DP 做 8 次扫描就是 1.00，不需要采样。同样的贪心口径下，GRPO 用完 19200 条回答是 0.93。

**怎么读**

- 左图：四种经典做法的差别只在 baseline，曲线几乎重合。这个任务里奖励没有共同偏移、每步有 128 条回答，baseline 的作用不明显（对比 9.5 和 11.3，那里的条件对无 baseline 的做法不利）。
- 中图：按训练步算，DAPO 最快，最后到 1.00；但它一共采样了 139853 条回答，是其他算法的 7.3 倍（12.3 展开）。DAPO、GSPO、GIPO 的预设都不加 KL 惩罚，离参考策略更远（KL 1.3–1.5，GRPO 1.11），熵也更低。
- 右图：在这个只有几千个状态的小 MDP 上，表格价值方法比所有策略梯度方法都省样本，DP 更是不用采样。这不说明 GRPO 这一族没用：真实 LLM 的"状态"是整段文本，列不出表，也不能对每个 token 的 Q 取 argmax；策略本身是预训练好的语言模型，只能在它的基础上小步调整。第 11 节里 Q-learning → DQN → 策略梯度的理由在这里同样成立。

### 12.2 GRPO 卡在哪，四个后继各改了什么

![GRPO 的四个缺陷与对应的后继](figures/group_po_grpo_defects.png)

上排是现象，下排是同一批运行里的内部量。红色是 GRPO（第四列是 PPO 的硬裁剪），蓝色是后继的改法。

**全对 / 全错的组不产生梯度（→ DAPO 的动态采样）**
- 设置：DigitSum 标准任务，每组只有 4 条回答，200 步，5 个种子。
- 现象：GRPO 最终采样正确率 0.85；加上动态采样后 0.99，第 58 步就过了 0.8（GRPO 是第 99 步）。
- 原因：一组回答全错或全对时，组内优势全是 0，这一组不提供任何梯度。下排：每组 4 条时，开头 10 步有 78% 的组是这样（大多是全错），最后 10 步是 89%（大多是全对）；每组 16 条时开头是 43%。
- DAPO 的改法：把这些组丢掉，继续采样，直到凑满一个 batch 的"有对有错"的组。代价见 12.3。
- 另一条路是加大组：每组 16 条的 GRPO 也到了 0.99，一共采样 51200 条；动态采样用了 102886 条。

**逐 token 的比值与裁剪（→ GSPO）：这里没有复现出崩溃**
- 设置：长回答任务（平均约 14 个 token），同一批数据用 8 轮、步长 0.1、不加 KL，让裁剪真正起作用；150 步，5 个种子。
- 现象：两者都学到了 0.99 以上，GRPO 第 33 步过 0.8，GSPO 第 22 步。GSPO 论文报告的现象是 GRPO 在大模型、长回答上训练崩溃，这个表格玩具里没有出现。
- 内部的区别是真实存在的：GRPO 逐 token 裁剪，同一条回答里可以只有一部分 token 被裁掉，这样的回答平均占 6%，训练早期最高到 53%；GSPO 一条回答共用一个比值，要么整条有梯度，要么整条没有，这个比例恒为 0。
- 为什么没复现：表格策略里每个状态的 logits 互不影响，一个 token 的比值偏大不会连带影响别的状态；论文里的不稳定来自大网络上逐 token 比值的噪声。要看到它，需要有参数共享的模型。

**整条轨迹一个优势（→ GiGPO 的步级优势）**
- 设置：不打滑的 FrozenLake，策略是 16×4 的 logits 表，每次迭代从起点采 4 组 × 8 条轨迹，回合回报 = 是否到达终点，60 次迭代，12 个种子。
- 现象：两者的采样成功率都到 0.997 以上，速度也一样（第 14 次迭代过 0.9）。差别在路径质量：GRPO 的成功轨迹平均 8.3 步（各种子 6.6–11.8），最短路是 6 步；按 argmax 贪心解码时，只有一半种子的策略能走到终点。GiGPO 是 6.0 步，贪心解码 12 个种子全部成功。
- 原因：GRPO 给整条轨迹一个优势，成功轨迹里撞墙白走的那一步，拿到的优势和其他步一样（+0.29 对 +0.30）。而且回报只有成功 / 失败两种，一旦所有轨迹都成功，优势全是 0，再没有信号去掉绕路；贪心解码时，某个状态的 argmax 恰好是撞墙，就永远走不出去。GiGPO 在同一个状态的各步之间比较折扣回报（γ = 0.95），白走一步的回报更低：撞墙步的平均优势是 −0.52，其余步 +0.44。
- 需要说明：这个差别来自步级回报里的折扣；学会"能到终点"的速度两者没有区别。在 DigitSum 这种只有末尾给奖励的单轮任务上，GiGPO 与 GRPO 的正确率也差不多（12.1）。

**硬裁剪 + 回放：稳，但前期慢（→ GIPO）**
- 设置：CartPole，actor-critic，每轮只采 256 步，在最近 32 批（8192 步）数据上更新，步长 1e-3，4 万步，5 个种子。三条线只差策略梯度里每个样本的乘子（见 `replay_run` 的说明）。灰线是不回放的 PPO。
- 现象：回放本身很有用：不回放时 4 万步的训练回报只有 314（中位数），回放 + 硬裁剪在 3 万步时中位数已是 500，后半程各种子的最低点也有 425。GIPO 前期更快：1 万步时 235 对 153，2 万步时 481 对 426。
- 内部：硬裁剪让最旧的四分之一数据里约 20% 的样本完全没有梯度；GIPO 不丢任何样本，但把这部分数据的权重平均压到 0.71。所以 GIPO 前期更快，并不是因为它"用上了更多旧数据"，而是因为它每次更新走得更远（12.3）。
- GIPO 论文针对的是数据极其陈旧、硬裁剪几乎把所有样本都裁掉的情形；这里的陈旧程度没到那一步，硬裁剪的损失不大。

### 12.3 四个后继各自的坑

![DAPO、GSPO、GiGPO、GIPO 各自的坑](figures/group_po_successor_pits.png)

红色和黄色是后继踩坑的设置，蓝色是对照。

**DAPO：按采样量算，动态采样并不划算**
- 设置：与 12.2 第一列相同的运行，横轴换成已采样的回答数。
- 现象：同样用 12800 条回答，GRPO 的采样正确率是 0.85，DAPO 是 0.80。DAPO 最终到 1.00，但一共用了 104550 条，是 GRPO 的 8 倍。
- 原因：下排。DAPO 开头每步平均采 236 条才凑满 64 条"有对有错"的回答；第 60 步以后，大多数题已经全对，每步都采满上限 640 条（10 轮）也凑不满。
- 所以 DAPO 省的是梯度更新的次数，不是采样量。真实训练里它从一个很大的题库里换题，不会像这里反复采同样的 16 道题；但"越到后期合格的组越少"是一样的。全错的题同样会被丢掉，动态采样并不能让模型学会它完全不会的题。
- 另外，DAPO 去掉了 KL 惩罚，最后的熵只有 0.05（GRPO 0.41），策略几乎是确定性的。

**GSPO：裁剪范围不能照搬**
- 设置：长回答任务，每批数据用 2 轮，150 步，5 个种子。GSPO 取三种裁剪范围，对照是逐 token 裁剪的 GRPO（ε = 0.2）。
- 现象：照搬论文的 (3e-4, 4e-4) 时学得明显慢，第 50 步的采样正确率是 0.30（GRPO 0.60），最终 0.87，有一个种子没到 0.8。沿用 GRPO 的 0.2 时与 GRPO 几乎一样（0.61）。
- 原因：序列级比值是逐 token 比值的几何平均，回答越长越接近 1。论文的范围是为几千个 token 的回答定的；这里的回答只有十几个 token，同样的范围会让 33% 的 token 没有梯度。反过来，0.2 对序列级比值太宽，被裁剪的 token 只有 0.1%，等于没有约束。
- 本工程的默认值 (0.03, 0.04) 是论文的 100 倍，被裁剪的 token 占 8%。换任务、换回答长度都要重新定。

**GiGPO：观测几乎不重复时，退回 GRPO**
- 设置：与 12.2 第三列相同，但每一步的观测里多带一个随机的"无关细节"（1、64 或 4096 种取值），只有观测完全相同的步才归为一组。这模拟文本观测里的时间戳、措辞差异：环境状态相同，观测却不同。
- 现象：64 种观测时只有 13% 的步能找到同伴，GiGPO 仍然学到 6.2 步，贪心解码全部成功；4096 种观测时这个比例不到 1%，结果是 8.4 步、贪心解码成功率 0.50，和 GRPO（8.3 步、0.50）一样。
- 原因：找不到同伴的步，步级优势就是 0，GiGPO 的优势退化成 GRPO 的。它相当耐受（13% 就够），但前提是确实有状态重复出现。
- 单轮生成任务里，"状态"是到目前为止的全部文本，几乎不会重复，所以 GiGPO 是为多步的环境交互设计的。论文里另有按相似度分组的做法，这里没有实现。

**GIPO：前期更快，后期不如硬裁剪稳**
- 设置：与 12.2 第四列相同，另加 σ = 0.5 和不加任何限制两条线。
- 现象：硬裁剪在后半程 5 个种子的最低点都不低于 425。GIPO（σ = 1）有 3 个种子在后半程掉到过 30、59、90；σ = 0.5 更差，最后有两个种子停在 106 和 33；不加限制时有两个种子停在 149 和 315。
- 原因：下排。硬裁剪时单次更新的 KL 中位数是 0.0017，最大 0.02；GIPO 是 0.038 和 9.9，44% 的更新超过 0.05；不加限制时是 0.058 和 6.3。高斯权重只是把远离 1 的比值压低，没有硬边界，步长一大就拦不住。
- 两种机制还有一个结构上的区别：PPO 的裁剪只在"已经改过头"的一侧把梯度归零，往回拉的梯度保留；高斯权重两侧对称，往回拉的梯度也一起被压低。
- 需要说明：这里的步长是 1e-3，网络只有几千个参数。步长 3e-4、回放 8 批、每批用 4 轮时（没有放进默认运行，4 个种子），硬裁剪最后都是 500，GIPO 是 500 / 500 / 500 / 444。GIPO 论文用的步长是 3e-6，σ 取 0.5–1.0；这个实验说明的是高斯权重不能代替对步长的控制，和第 11 节 PPO 那一列是同一个教训。

### 12.4 连起来看

- 四个后继改的是 GRPO 训练循环里不同的环节：DAPO 改采样和裁剪范围，GSPO 改重要性比值的粒度，GiGPO 改优势的粒度，GIPO 改裁剪的形状。它们互不冲突，实际系统里常常混用。
- 每个改动都对应一个具体的失效情形：组内奖励全相同、逐 token 比值在大模型上噪声太大、一条轨迹里好坏步骤混在一起、数据太旧被裁光。不在那个情形里，改动的收益就很小，甚至有代价：采样量（DAPO）、要重新标定的裁剪范围（GSPO）、对状态重复的依赖（GiGPO）、稳定性（GIPO）。
- 这一节有两处没有复现出论文里的现象，图和文字都照实写了：GRPO 逐 token 裁剪的崩溃（表格策略没有参数共享），以及 GIPO 相对硬裁剪的稳定性优势（这里反而是硬裁剪更稳）。这些结论只对这里的小环境成立。
- 种子数：DigitSum 和 CartPole 各 5 个，FrozenLake 12 个。数字用来说明方向和量级。
