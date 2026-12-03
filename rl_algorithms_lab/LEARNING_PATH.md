# 强化学习掌握路线：从 Bellman 方程到 GRPO

这份路线把本工程变成一门可以"做"的课。读懂代码不等于掌握算法——掌握的标志是：能从空白处写出更新公式、能预测改一个超参会发生什么、能解释训练曲线为什么长这样。所以每个阶段都是同一个循环：

```
读（公式 + 对应代码） → 写（exercises 挖空题，自动判题） → 跑（实验，先预测再看结果） → 答（自测题）
```

所有命令都在仓库根目录（包含 `rl_algorithms_lab/` 的那一层，例如 `LLM_test`）下执行（与 README 一致），以下简写 `python` 为 `rl_algorithms_lab/.venv/bin/python`。

| 你要做的事 | 命令 | 依赖 |
|---|---|---|
| 查看练习进度 / 下一题 | `python -m rl_algorithms_lab.exercises.check` | numpy |
| 只判某阶段或某题 | `... check --stage 3`，`... check --only E6.3` | numpy |
| 跑全部经典小实验（2–4 分钟，其中 TRPO vs PPO 1–2 分钟、损失解剖 20–40 秒） | `python -m rl_algorithms_lab.experiments` | numpy, matplotlib |
| 只跑 TRPO vs PPO 对比 | `python -m rl_algorithms_lab.experiments.trpo_vs_ppo` | numpy, matplotlib |
| 损失解剖：每种算法损失的每一项怎么变 | `python -m rl_algorithms_lab.experiments.loss_anatomy` | numpy, matplotlib |
| GRPO 及其后继 DAPO / GSPO / GiGPO / GIPO：对比、GRPO 卡在哪、后继各自的坑（README 第 12 节，约 2–5 分钟） | `python -m rl_algorithms_lab.experiments.group_po` | numpy, matplotlib |
| 每个算法卡在哪：九种算法的失败曲线（约 4 分钟，不在上面的默认列表里） | `python -m rl_algorithms_lab.experiments.failure_modes` | numpy, matplotlib |
| Bug Hunt：从训练曲线和算法内部找 bug（规则见 `bug_hunt/README.md`） | `python -m rl_algorithms_lab.bug_hunt` | numpy, matplotlib |
| LLM 风格 RL 对比（几秒） | `python -m rl_algorithms_lab.llm_rl.train --compare` | numpy, matplotlib |
| 9 个算法训练（含 TRPO） | `python -m rl_algorithms_lab.train --algo trpo` | + torch, gymnasium |
| 全部测试 | `python -m pytest rl_algorithms_lab/tests -q` | + torch, gymnasium |

实验图片输出到 `rl_algorithms_lab/runs/experiments/`，LLM 实验输出到 `rl_algorithms_lab/runs/llm_rl/`。每个实验的参考结果图保存在 `figures/`，逐图分析与算法之间的对比结论见 README 第 9 节；先写预测、自己跑完，再拿来对照。学完阶段 6 后，做 `bug_hunt/` 的第 1 轮（PPO）：先看症状图写诊断，再用 `inspect` 看算法内部确认，最后定位、修复 bug。

**规则**：做练习时不要打开 `exercises/_solutions.py`。卡住 20 分钟以上再看，看完关掉，重新独立写一遍。跑实验前先在纸上写下你的预测。

---

## 全景图

```
                 已知模型                         不知道模型，只能采样
                 ────────                         ────────────────────
  预测 V^π   │  阶段1 策略评估 (DP)        →    阶段2 MC / TD(0)
  控制 π*    │  阶段1 价值/策略迭代        →    阶段3 SARSA / Q-learning / Expected SARSA / Double Q
                                                     │ 状态太多 → 函数近似
                                                     ▼
  基于价值                                        阶段4 DQN（回放、目标网络、Double DQN）
  基于策略                                        阶段5 REINFORCE（策略梯度定理、baseline）
  两者结合                                        阶段6 Actor-Critic → GAE → PPO-Clip
                                                  阶段6b 信任域：自然梯度 → TRPO（PPO 的"硬约束"前身）
                                                     │ 动作 = token，奖励 = 规则判定
                                                     ▼
                                                  阶段7 LLM RL：RLOO / GRPO / PPO + KL
```

从一个算法到下一个算法，每一步都是因为前一个在某处卡住了。README 第 11 节把这九处"卡住"实际跑了出来：每进入一个新阶段之前，先看上一个算法的那一列（先读表格里的"怎么让它失败"，预测曲线，再看图）。

贯穿全程的四条主线，每学一个算法都问一遍：

1. **目标里用了什么**：真实回报 G（MC）还是估计值 V(s')（bootstrap）？→ 偏差与方差。
2. **数据从哪来**：当前策略（on-policy）还是任意策略（off-policy）？→ 能否复用旧数据，是否需要重要性采样。
3. **探索靠什么**：ε、熵、温度、乐观初值、组内采样多样性。
4. **回合怎么结束**：terminated 不 bootstrap；truncated 仍 bootstrap 但不跨回合传递（README 第 4 节）。

---

## 阶段 0：问题设定——回报、价值与探索

**目标**：说清楚 MDP 五元组、回报 G_t、V^π 与 Q^π 的定义，以及为什么"探索-利用"是 RL 独有的问题。

- 回报：`G_t = r_t + γ r_{t+1} + γ² r_{t+2} + …`；价值：`V^π(s) = E_π[G_t | s_t = s]`，`Q^π(s,a) = E_π[G_t | s_t=s, a_t=a]`
- Bellman 期望方程：`V^π(s) = Σ_a π(a|s) Σ_{s'} P(s'|s,a)[r + γ V^π(s')]`
- 读代码：`envs.py`（FrozenLake / CartPole 如何构造，`export_mdp` 把转移模型导出成 `mdp.json`）
- 实验：

```bash
python -m rl_algorithms_lab.experiments.bandit_exploration
```

预测：纯贪心、ε=0.1、ε=0.01、乐观初值、UCB 谁的长期表现最好？参考结果（1000 步，2000 次平均）：贪心最优动作比例约 35%，ε=0.1 约 80%，乐观初值与 UCB 约 85%；ε=0.01 起步最慢，步数足够多时平均奖励会反超 ε=0.1。

**自测**
1. 为什么纯贪心在老虎机上会锁死？乐观初值为什么只在早期有效？
2. γ 的两种解释：数学上保证收敛 vs 建模上"未来不确定"。CartPole 用 γ=0.99，有效视野大约多少步？

<details><summary>提示</summary>

1. 一旦某臂的估计高于其他臂的初值，就再也不会试其他臂；乐观初值靠"每试一次就失望"推动尝试，但估计收敛后探索动力消失，对非平稳问题无效。
2. 有效视野约 1/(1-γ) = 100 步。
</details>

---

## 阶段 1：已知模型——动态规划

**目标**：理解 Bellman 备份是一个压缩映射；能写出策略评估、价值迭代、策略迭代。

- 价值迭代：`V ← max_a Σ_{s'} P(s'|s,a)[r + γ(1-done)V(s')]`
- 读代码：`algorithms/dp.py`（`action_values` 是一切的核心），`tabular_train.py` 中 DP 分支
- 练习：**E1.1 Bellman 备份、E1.2 策略评估（判题会和线性方程组的解析解对比）、E1.3 价值迭代**
- 跑：

```bash
python -m rl_algorithms_lab.train --algo dp --dp-method value-iteration
python -m rl_algorithms_lab.train --algo dp --dp-method policy-iteration --slippery
python -m rl_algorithms_lab.visualize --run <上一步输出目录>
```

观察 `train_updates.csv` 中的 Bellman 残差：价值迭代按 γ 的几何速度下降；策略迭代只需几轮。打滑地图上最优策略为什么会"绕远"、甚至故意朝墙走？

**自测**
1. 策略评估也可以直接解 `(I - γP_π)V = r_π`。为什么大规模问题不这么做？
2. 价值迭代每步只做一次评估，为什么仍收敛到最优？
3. DP 需要 `P(s'|s,a)`。接下来所有算法都在想办法绕开它——分别用什么代替？

<details><summary>提示</summary>

1. 求逆是 O(S³)，且需要完整模型。 2. Bellman 最优算子本身是 γ-压缩映射，唯一不动点就是 V*。 3. MC 用完整回报样本，TD 用单步样本 + 自己的估计。
</details>

---

## 阶段 2：不知道模型——MC 与 TD 预测

**目标**：理解"用样本代替期望"，以及 bootstrap 带来的偏差-方差权衡。

- MC：`V(s) ← V(s) + α (G_t - V(s))`，目标无偏、方差大，必须等回合结束
- TD(0)：`V(s) ← V(s) + α (r + γV(s') - V(s))`，目标有偏（用了估计值）、方差小，每步可更新
- 读代码：`algorithms/mc.py`（注意"先逆序算回报、再正序判首次访问"）、`algorithms/td.py`
- 练习：**E2.1 折扣回报、E2.2 首次访问 MC（陷阱：写成 last-visit）、E2.3 TD(0)**
- 实验：

```bash
python -m rl_algorithms_lab.experiments.mc_vs_td
python -m rl_algorithms_lab.train --algo td --episodes 15000   # 看 value_rmse 曲线
```

预测：同样 100 个回合，TD(0) 与 MC 谁的 RMSE 更低？α 增大会怎样？参考：TD(0) α=0.05 最终约 0.03，MC 最好约 0.08；α 越大前期越快、后期平台越高。

**自测**
1. 为什么 TD 能在线学习而 MC 不能？对"永不结束"的任务意味着什么？
2. 常数步长 α 下估计会收敛到一个点吗？为什么曲线有平台？
3. 工程中 MC 训练把时间上限放宽到 10000 步，截断时直接报错。为什么不能把截断回合当完整回合用？

<details><summary>提示</summary>

1. TD 目标只需下一步；无终止任务 MC 无法计算 G。 2. 不会，会在真值附近以与 α 成正比的幅度抖动；要收敛需 Σα=∞、Σα²<∞。 3. 截断回合的 G 少算了之后的奖励，是有偏样本。
</details>

---

## 阶段 3：表格控制——on-policy 与 off-policy

**目标**：能讲清 SARSA、Q-learning、Expected SARSA 三个目标的唯一区别，以及它为什么导致完全不同的行为；理解 max 带来的过估计。

| 算法 | TD 目标 | 学到的是哪个策略的价值 |
|---|---|---|
| SARSA | `r + γ Q(s', a')`，a' 实际采样 | 行为策略（含探索） |
| Expected SARSA | `r + γ Σ_b π(b\|s') Q(s', b)` | 行为策略，方差更小 |
| Q-learning | `r + γ max_b Q(s', b)` | 贪心策略（off-policy） |
| Double Q | `r + γ Q_B(s', argmax_b Q_A(s', b))` | 贪心策略，去除过估计 |

- 读代码：`algorithms/sarsa.py`、`q_learning.py`、`tabular_train.py`（ε 线性衰减、随机打破并列）
- 练习：**E3.1 ε-greedy 概率、E3.2–E3.5 四种目标**
- 实验（工程里最重要的两个对比）：

```bash
python -m rl_algorithms_lab.experiments.cliff_sarsa_vs_q          # 固定 ε=0.1
python -m rl_algorithms_lab.experiments.cliff_sarsa_vs_q --decay  # ε 衰减到 0
python -m rl_algorithms_lab.experiments.maximization_bias
```

预测：悬崖上谁的训练期回报更高？谁的贪心路径更短？参考（固定 ε=0.1）：Q-learning 贪心路径 13 步（贴着悬崖），但训练中最后 100 回合平均回报约 -51；SARSA 走远离悬崖的路，回报约 -27；Expected SARSA 约 -21。ε 衰减后三者差距消失。最大化偏差实验中，前 20 回合 Q-learning 有约 80% 选"左"（错误），Double Q 约 44%，最终接近 5%。

**自测**
1. Q-learning 是 off-policy，为什么仍需要 ε-greedy？
2. "SARSA 更保守"是优点还是缺点？在真实机器人上你会选哪个？
3. 为什么 max 会过估计？写出 `E[max_i X_i] ≥ max_i E[X_i]` 并解释。

<details><summary>提示</summary>

1. off-policy 只说明目标与行为策略无关，但数据仍要覆盖足够的状态动作。 2. 训练期间要承担探索代价时（真实设备），SARSA 学到的价值反映了真实风险。 3. 噪声估计取 max 会挑中"运气好"的那个；Jensen 不等式（max 是凸函数）。
</details>

---

## 阶段 4：函数近似——DQN

**目标**：理解从表格到神经网络时什么坏了（致命三角：函数近似 + bootstrap + off-policy），以及经验回放、目标网络、Huber、Double DQN 分别修补了什么。

- 目标：`y = r + γ(1-terminated) max_b Q_target(s', b)`，最小化 `Huber(Q_θ(s,a) - y)`，y 不回传梯度
- 读代码：`algorithms/dqn.py`（`ReplayBuffer` 环形覆盖、`dqn_targets` 中 truncated 不屏蔽 bootstrap、目标网络每 250 次优化同步）
- 练习：**E4.1 DQN 目标、E4.2 Double DQN 目标、E4.3 Huber 损失**
- 跑与消融（新增开关 `--double-dqn`）：

```bash
python -m rl_algorithms_lab.train --algo dqn --steps 60000
python -m rl_algorithms_lab.train --algo dqn --steps 60000 --double-dqn
python -m rl_algorithms_lab.train --algo dqn --steps 60000 --target-interval 1   # 近似去掉目标网络
```

**诊断挑战**：README 中 DQN 在 60k 步只拿到约 95 分（种子 1、2 分别约 57、91），而 REINFORCE / PPO 能到 500。这不是 DQN"不行"，而是这组超参在这个预算下不够好。请自己找原因并修复，把每次改动和结果记录下来。线索：ε 在前 30k 步才降到 0.05；每 4 步更新一次，总共约 1.5 万次梯度更新；目标网络约每 1000 个环境步才同步一次；看 `train_updates.csv` 里 loss 是否持续上升（Q 值发散的征兆）。可调参数：`--train-frequency`、`--target-interval`、`--learning-rate`、`--epsilon-end`、`--steps`、`--double-dqn`，至少用 3 个种子比较。

**自测**
1. 去掉经验回放会发生什么？（样本相关性 + 灾难性遗忘）
2. 目标网络为什么能稳定训练？它和"监督学习的固定标签"有什么关系？
3. DQN 能直接用于连续动作吗？为什么？

---

## 阶段 5：策略梯度——REINFORCE

**目标**：自己推出策略梯度定理；理解 baseline 为什么无偏且能降方差。这是通往 PPO 和 GRPO 的必经之路。

推导（请在纸上完成）：

```
∇J(θ) = ∇ Σ_τ p_θ(τ) R(τ) = Σ_τ p_θ(τ) ∇log p_θ(τ) R(τ)          # log-derivative trick
      = E_τ[ Σ_t ∇log π_θ(a_t|s_t) · R(τ) ]                        # 环境转移与 θ 无关
      = E_τ[ Σ_t ∇log π_θ(a_t|s_t) · (G_t - b(s_t)) ]               # 因果性 + E[∇log π]=0
```

- 读代码：`algorithms/policy_gradient.py`（为什么乘 γ^t？为什么必须用当前策略的新数据？）
- 练习：**E5.1 ∇log softmax（结果是 onehot − π）、E5.2 REINFORCE 梯度**
- 实验：

```bash
python -m rl_algorithms_lab.experiments.pg_baseline_variance
python -m rl_algorithms_lab.train --algo policy-gradient --steps 60000
python -m rl_algorithms_lab.train --algo policy-gradient --steps 60000 --pg-baseline mean
```

参考：奖励整体加上常数 offset=20 后，无 baseline 的梯度均方误差从 0.12 涨到 40.8，RLOO baseline 仍约 0.12；offset=10 时 300 次更新后选中最优臂概率：无 baseline 约 0.48，RLOO 约 0.92。CartPole 每步奖励都是 +1、回报全为正，正是需要 baseline 的情形；用多个种子比较两条命令。

**自测**
1. 证明 `E_{a~π}[∇log π(a|s) b(s)] = 0`。b 能依赖动作吗？
2. REINFORCE 为什么不能用经验回放？如果非要用，需要乘什么？（→ 阶段 6 的 ratio）
3. 熵为什么会塌缩？塌缩后梯度为什么变小？

<details><summary>提示</summary>

1. `Σ_a π ∇log π · b = b ∇Σ_a π = b ∇1 = 0`；依赖动作会引入偏差（除非额外修正）。 2. 旧数据来自旧策略，需要重要性权重 π_θ/π_old。 3. 正反馈让高概率动作越来越高；π 接近 one-hot 时 onehot−π ≈ 0。
</details>

---

## 阶段 6：Actor-Critic、GAE 与 PPO

**目标**：理解 critic 如何把回合级信号变成逐步信号（GAE 在 TD 与 MC 之间插值），以及 PPO 如何安全地复用一批数据做多轮更新。

- GAE：`δ_t = r_t + γ(1-term)V(s_{t+1}) - V(s_t)`，`A_t = δ_t + γλ(1 - done_t) A_{t+1}`
- PPO-Clip：`L = E[min(ρA, clip(ρ, 1-ε, 1+ε)A)]`，ρ = π_θ/π_old。在 θ=θ_old 处它的梯度就是策略梯度；clip 让 ρ 离 1 太远时梯度变 0。
- 读代码：`algorithms/ppo.py`（`compute_gae` 如何处理截断、优势标准化、`approx_kl` 监控、梯度裁剪 0.5）
- 练习：**E6.1 GAE（含 terminated/truncated 区分）、E6.2 PPO 目标、E6.3 PPO 梯度（核心题，判题与数值梯度对比）**
- 实验：

```bash
python -m rl_algorithms_lab.experiments.ppo_clip_and_kl
python -m rl_algorithms_lab.train --algo ppo --gae-lambda 0.0   # 纯 TD 优势
python -m rl_algorithms_lab.train --algo ppo --gae-lambda 1.0   # MC 回报减 V
python -m rl_algorithms_lab.train --algo ppo --update-epochs 40 --clip-ratio 0.2  # 更激进地复用同一批数据
```

看 `train_updates.csv` 中的 `approx_kl`、`kl` 和 `entropy`：update_epochs 很大时 KL 会怎样？（`approx_kl` 是各 minibatch 更新**前**的 k3 估计的平均；`kl` 是整轮更新**后**整批状态上的精确 KL(π_old‖π_new)，与阶段 6b 中 TRPO 约束的是同一个量。）

**自测**
1. E6.3 里，A>0 且 ratio < 1-ε 时梯度为什么**不是** 0？这对稳定性意味着什么？
2. 为什么 PPO 把优势在 batch 内标准化？对 GRPO 有什么启发？
3. truncated 时 δ 要 bootstrap，但 GAE 递推要切断——各自防止了什么错误？

<details><summary>提示</summary>

1. min 只裁掉"已经足够好"的一侧；变坏的方向始终有梯度把它拉回（悲观下界）。 2. 让学习率对奖励尺度不敏感——GRPO 的组内 (r-mean)/std 是同一思想按 prompt 分组。 3. 前者避免把时间上限当成真终止（低估价值），后者避免把 reset 后新回合的优势串进来。
</details>

---

## 阶段 6b：信任域——自然梯度与 TRPO

**目标**：理解"步子别迈太大"为什么要在**策略空间（KL）**里衡量而不是参数空间；能推出 TRPO 的更新公式，说清共轭梯度、Fisher-向量积、线搜索各自解决什么问题；能用实验数据说明 TRPO 与 PPO 的取舍。PPO 正是 TRPO 的一阶、软约束近似，学完这一节再回看 PPO 的 clip 会更清楚它在近似什么。

TRPO 每批数据只更新一次策略，求解一个带约束的问题：

```
max_θ  L(θ) = E_{s,a~π_old}[ π_θ(a|s)/π_old(a|s) · A(s,a) ]          # 替代目标，θ=θ_old 处梯度就是策略梯度 g
s.t.   KL̄(θ) = E_s[ KL(π_old(·|s) ‖ π_θ(·|s)) ] ≤ δ                     # 信任域，δ = max_kl
```

在 θ_old 处展开：`L ≈ gᵀΔ`，`KL̄ ≈ ½ΔᵀFΔ`（F = KL̄ 的 Hessian = Fisher 信息矩阵）。拉格朗日条件 `g = λFΔ` 给出

```
Δ = sqrt(2δ / gᵀF⁻¹g) · F⁻¹g          # F⁻¹g 就是自然梯度方向
```

三个工程问题与对应的解法：

| 问题 | 解法 | 代码 |
|---|---|---|
| F 是 P×P（P=参数量），存不下也求不了逆 | 共轭梯度只需要 Fv；Fv 用"对 (∇KL̄·v) 再求一次导"得到，约等于 2 次反传 | `conjugate_gradient`、`fisher_vector_product` |
| logits 整体平移不改变 π，F 奇异 | 阻尼：用 F + λI（`cg_damping=0.1`） | 同上 |
| 二次 / 一阶近似在大步长时不准 | 回溯线搜索：步长 × 0.8 直到"真实 KL ≤ δ 且 L 变大"，否则整批放弃 | `trpo_step` |

- 读代码：`algorithms/trpo.py`（torch 版；critic 与 PPO 的价值项设置相同，只是单独用 Adam 优化）；`experiments/trpo_vs_ppo.py`（同一算法的 numpy 版，`MLP.jvp / vjp` 手写前向 / 反向模式，`trpo_update` 里一行 `Jᵀ(diag π − ππᵀ)Jv/N` 看清 Fisher 的结构）
- 练习：**E6.4 共轭梯度、E6.5 Fisher-向量积（= KL 的 Hessian）、E6.6 TRPO 满步长、E6.7 回溯线搜索**
- 实验（先写预测）：

```bash
python -m rl_algorithms_lab.experiments.trpo_vs_ppo                                    # 1–2 分钟
python -m rl_algorithms_lab.experiments.trpo_vs_ppo --seeds 0 1 2 3 4 --max-kl 0.01 0.03
python -m rl_algorithms_lab.experiments.trpo_vs_ppo --seeds 0 1 2 3 4 --trpo-critic-epochs 40
python -m rl_algorithms_lab.train --algo trpo                                          # torch 版，max_kl=0.01
python -m rl_algorithms_lab.benchmark --algorithms ppo trpo --seeds 0 1 2
python -m rl_algorithms_lab.visualize --suite <上一步输出目录>     # 生成 compare_policy_updates.png
```

TRPO 的 `train_updates.csv`：`kl`（更新后的精确 KL，必然 ≤ max_kl）、`step_fraction`（线搜索接受的步长比例，0 表示整批放弃）、`surrogate_gain` / `expected_gain`（实际 / 一阶预测的替代目标提升）、`loss`（这里是 critic 的价值损失）。

参考结果——第一部分（3 臂老虎机、精确梯度，δ=0.01；初始 π(最优臂) ≈ 0.02）：

| 方法 | π(最优臂) 达到 0.9 的迭代数：logits = 0.5θ / θ / 2θ | 单步 KL 最大 |
|---|---|---:|
| 普通策略梯度（lr=1） | >150 / >150 / 95 | 0.019（只在 2θ 逃离平台时出现） |
| TRPO | 19 / 19 / 19（三条曲线逐点相同） | 0.010 |

参考结果——第二部分（CartPole，numpy 版，5 个种子 × 6 万步，rollout 1024；"达到 475"指训练时最近 20 回合平均回报首次 ≥ 475，取中位数；所有设置最终贪心评估都 ≈ 500）：

| 设置 | 达到 475 | 每次更新 KL 中位 / 最大 | KL > 0.01 的更新 | 每种子耗时* |
|---|---:|---:|---:|---:|
| TRPO δ=0.01 | 40k（5/5） | 0.0078 / 0.0100 | 0% | 6.3 s |
| TRPO δ=0.01，critic 训练 40 轮 | 25k（5/5） | 0.0079 / 0.0099 | 0% | 12.5 s |
| TRPO δ=0.03 | 54k（3/5） | 0.0215 / 0.0297 | （从未超过 0.03） | 6.3 s |
| PPO 10 epochs（工程默认） | 51k（4/5） | 0.0041 / 0.0229 | 3% | 7.5 s |
| PPO 40 epochs | 18k（5/5） | 0.0055 / 0.0173 | 16% | 22.1 s |

\* 2 核 Xeon 2.1 GHz、纯 numpy；括号内为达到 475 的种子数。不同 numpy 版本 / CPU 的浮点细节会让轨迹略有不同（例如在 Apple Silicon + numpy 2.2 上默认 3 个种子时，PPO-10 三个种子都达到了 475，中位 49k），结论不变。torch 版（`--algo trpo`）超参相同、随机数流不同，数字也不会完全一样，结论应当一致。

怎么读这张表：

1. **约束是硬的**：TRPO 295 次更新的真实 KL 没有一次超过 δ；PPO 没有任何保证，10 轮时偶尔冲到 0.023，40 轮时 16% 的更新超过 0.01。
2. **critic 训练量相同时**（都是 10 轮），TRPO 比 PPO-10 学得更快、种子间更稳——它每一步都把信任域"用满"（80% 的更新 KL 落在 0.0056–0.0093），而 PPO-10 每步走多远很不均匀（10%–90% 分位 0.0016–0.0077，中位只有 0.004）。
3. **PPO 的真正优势是数据复用**：40 轮 × 16 个 minibatch = 每批 640 次 Adam 步，CartPole 上 clip + 小学习率 + 梯度裁剪足以兜住，于是最快。但其中一部分来自 critic：PPO 的价值项与策略一起训练，epoch 变 40 时 critic 也多训练 4 倍；给 TRPO 的 critic 同样 40 轮，TRPO 从 40k 提前到 25k。比较算法时要把"策略更新规则"和"配套部分"分开看。
4. **δ 不是越大越好**：δ=0.03 反而更慢、2 个种子没达到 475——1024 步估计的梯度有噪声，信任域越大，沿噪声方向走得越远。
5. **线搜索几乎不回退**（99% 接受满步长），因为阻尼让二次模型偏保守，真实 KL ≈ 0.78δ；一阶模型预测的提升与实际提升之比约 0.95。
6. **为什么 PPO 赢了**：小网络上 TRPO 每次更新并不贵，但在大模型上 Fisher-向量积要二阶反传，共轭梯度和线搜索都要整批数据；它与 dropout、actor/critic 参数共享配合不好（PPO 论文开篇就以此为动机），放进混合精度、数据并行的大规模训练也很别扭。PPO 用 clip + 多轮 minibatch SGD 拿到了大部分好处。LLM 场景里 verl 等框架用的也是 PPO-clip，再加上对参考模型的 KL（loss 或 reward 中），本质上都是 TRPO 信任域的一阶、软约束近似。

**自测**
1. 为什么用 KL 而不是 ‖Δθ‖ 限制步长？第一部分的实验说明了什么？
2. 从 `max gᵀΔ s.t. ½ΔᵀFΔ ≤ δ` 推出 Δ 的表达式。
3. 为什么不直接求 F⁻¹？CartPole 的 actor 有多少参数？一个 7B 模型呢？
4. 已经把步长缩放到"二次近似下 KL = δ"，为什么还要线搜索？
5. PPO 的 clip 能保证每次更新 KL ≤ 某个值吗？实践中用什么补救？
6. F 为什么奇异？阻尼 λ 的代价是什么？
7. 把奖励整体乘 10，TRPO 的一次更新会变吗？（E6.6 的最后一项检查）

<details><summary>提示</summary>

1. 参数距离依赖参数化：logits 写成 2θ 还是 0.5θ，同样的 ‖Δθ‖ 对应完全不同的策略变化；KL 只看分布本身，所以 TRPO 在三种参数化下轨迹逐点相同。π(最优臂) 很小时普通梯度 ∝ π(最优臂)，几乎为 0；乘上 F⁻¹ 正好抵消这个 π 因子——在 logits 空间里，自然梯度方向就是优势向量 μ − J，所以能直接逃出平台。
2. 拉格朗日：`g = λFΔ` ⇒ `Δ = F⁻¹g/λ`；代回 `½ΔᵀFΔ = δ` 得 `1/λ = sqrt(2δ / gᵀF⁻¹g)`。
3. 4·64+64 + 64·64+64 + 64·2+2 = 4610 个参数，F 有约 2100 万个元素，勉强能存；7B 模型的 F 有 4.9×10¹⁹ 个元素。CG 只需要 Fv，每次约等于两次反传，10 次迭代就够用。
4. 二次近似在大步长时不准（这里还加了阻尼）；替代目标的一阶近似可能高估收益；线搜索用真实 KL 和真实替代目标把关，是"硬约束"的来源。
5. 不能。clip 只让越界样本的梯度为 0，不会把已经越界的 ratio 拉回，minibatch 之间还会互相推动；epoch 越多越容易越界（实验中 PPO-40 有 16% 的更新 KL > 0.01）。常见补救是监控 approx_kl，超过 target_kl 就提前结束本轮 epoch，或调小学习率 / epoch 数。
6. logits 整体加常数不改变 π，所以 F·1 = 0（E6.5 的检查）。F + λI 保证正定、CG 不会除以 0；代价是步子变保守：真实 KL 只有约 0.78δ。
7. 不变：x 随 g 线性放大，sqrt(2δ / xᵀFx) 按同样倍数缩小，Δ 不变。普通梯度下降的步长会放大 10 倍；PPO 因为优势标准化基本不受影响——两种算法用不同方式获得了对奖励尺度的不变性。
</details>

---

## 阶段 7：LLM 后训练中的 RL

**目标**：把阶段 5–6 的每个零件映射到 LLM 训练：动作=token、回合=一次回答、奖励=规则判定（RLVR）。理解 RLOO、GRPO 为什么不需要 critic，KL 应该放在 loss 还是 reward 里，以及损失聚合方式的影响。

- 读代码：`llm_rl/task.py`（数字和任务）→ `llm_rl/policy.py`（表格版语言模型，采样与 old_log_prob）→ `llm_rl/losses.py`（PPO-clip + KL + 熵的**手写梯度**，测试中与数值梯度逐元素比对）→ `llm_rl/train.py`（一次迭代 = rollout → ref → reward → advantage → 多轮更新）
- 练习：**E7.1 GRPO 优势、E7.2 RLOO 优势、E7.3 KL 估计器 k1/k2/k3、E7.4 损失聚合**。做完 E6.1 和 E7.1–7.3 后，可以用你自己的实现训练：

```bash
python -m rl_algorithms_lab.llm_rl.train --compare --use-my-exercises
```

与 verl 的对应（配置名以你本地 verl 版本为准）：

| llm_rl 参数 / 概念 | verl 中的对应 |
|---|---|
| `--group-size G` | `actor_rollout_ref.rollout.n` |
| `--algo grpo / rloo / ppo` | `algorithm.adv_estimator = grpo / rloo / gae` |
| GRPO/RLOO 的 `--kl-coef`、`--kl-type k3` | `actor.use_kl_loss=True`、`actor.kl_loss_coef`、`actor.kl_loss_type=low_var_kl` |
| PPO 的 KL 放进 reward | `algorithm.use_kl_in_reward=True`、`algorithm.kl_ctrl.kl_coef` |
| `--clip-ratio` | `actor.clip_ratio` |
| `--agg-mode` | `actor.loss_agg_mode`（token-mean / seq-mean-token-mean / seq-mean-token-sum） |
| `--epochs`、`--minibatches` | `actor.ppo_epochs`、`actor.ppo_mini_batch_size` |
| `--entropy-coef` | `actor.entropy_coeff` |
| PPO 的 critic 表 + GAE + 优势白化 | critic worker、`algorithm.gamma / lam`、masked whiten |

实验（每条几秒；先写预测再跑）：

```bash
python -m rl_algorithms_lab.llm_rl.train --compare                           # 基线对比
python -m rl_algorithms_lab.llm_rl.train --algo grpo --group-size 2          # 组太小
python -m rl_algorithms_lab.llm_rl.train --algo grpo --group-size 16
python -m rl_algorithms_lab.llm_rl.train --algo grpo --kl-coef 0.5 --kl-type k3
python -m rl_algorithms_lab.llm_rl.train --algo grpo --kl-coef 0.5 --kl-type k1
python -m rl_algorithms_lab.llm_rl.train --algo reinforce --reward-shift 1   # 奖励整体 +1
python -m rl_algorithms_lab.llm_rl.train --algo grpo --epochs 8 --lr 0.2     # 激进复用，看 clip_frac
python -m rl_algorithms_lab.llm_rl.train --compare --agg-mode seq-mean-token-sum
```

参考结果（200 步、种子 0；"达到 0.8" 指采样正确率首次超过 0.8 的步数）：

| 设置 | 达到 0.8 | 最终正确率 | KL(π‖π_ref) | 现象 |
|---|---:|---:|---:|---|
| GRPO 默认 G=8 | 45 | 0.98 | 1.20 | 训练中平均约 70% 的组奖励全同 → 优势为 0，样本被浪费 |
| GRPO G=2 | 81 | 0.94 | 1.17 | 组越小，baseline 越噪，零优势组越多 |
| GRPO G=16 | 28 | 0.99 | 1.18 | 更多采样换更快学习 |
| GRPO kl=0.5, k3 | 未达到 | 0.56 | 0.32 | KL 真正被约束，代价是学得慢 |
| GRPO kl=0.5, **k1** | 44 | 0.91 | 1.39 | **k1 作为 loss 的梯度期望为 0**，KL 几乎没被约束 |
| REINFORCE reward+1 | 89 | 0.87 | 1.21 | 无 baseline 时所有样本都被推高；GRPO 结果与不加偏移完全相同 |
| PPO（token 级 critic） | 50 | 0.90 | 1.10 | 有一个 prompt 卡住；critic 在稀疏奖励下也要先学会 |
| REINFORCE / RLOO 默认 | 34 / 48 | 0.98 / 0.97 | 1.22 / 1.06 | 0/1 奖励且初始正确率低时，无 baseline 也能学 |

`seq-mean-token-sum` 与 `token-mean` 在这里差别很小：这个任务回答长度相近，而 Adam 会抵消损失整体的缩放。要看到长度偏差，可以把 `DigitSumTask` 的 `max_len` 调大，并让奖励与长度相关——这正好是一个小研究题。

**自测**
1. GRPO 用 (r-mean)/std，RLOO 用 leave-one-out 均值。哪个无偏？除以 std 改变了什么？（提示：难/易 prompt 的权重）
2. 为什么 k1 作为 reward 惩罚是合理的、作为 loss 却几乎没用？k3 作为 loss 的梯度是什么？
3. 一组全对或全错时 GRPO 优势为 0。DAPO 的 dynamic sampling 如何利用这一点？
4. token-mean 与 seq-mean-token-mean 下，长回答中每个 token 的权重各是多少？这与 Dr.GRPO 指出的长度偏差有何关系？
5. 这里的"语言模型"是查表，不共享参数。换成 Transformer 后，哪些结论会变？（例如：没见过的 prompt 也会被改变）

<details><summary>提示</summary>

1. RLOO 的 baseline 不含自身样本，严格无偏；GRPO 减去含自身的组均值，期望上相当于把梯度缩小 (G-1)/G，真正引入偏差的是除以组内 std——它放大了方差小（很难或很容易）的组的权重。
2. reward 中 −βk1 进入回报，经过 ∇log π 加权后期望梯度正是 −β∇KL(π‖π_ref)；作为 loss 直接求导时 ∇k1 = ∇log π，在 a~π 下期望为 0。k3 作为 loss 的梯度为 (1 − π_ref/π)∇log π，其期望是反向 KL(π_ref‖π) 的梯度——方向不同但同样把 π 拉向 π_ref，这正是实验中 k3 有效、k1 无效的原因。
3. 过滤掉零优势的组，持续采样直到 batch 中都是有信号的组。
4. token-mean：每个 token 权重相同，长回答总权重更大；seq-mean-token-mean：每条回答总权重相同，长回答中每个 token 权重被稀释（错误的长回答受罚更轻）。
</details>

---

### 阶段 7 之后：GRPO 的后继

GRPO 之后的几个算法各改训练循环里的一个环节：DAPO 改采样和裁剪范围，GSPO 改重要性比值的粒度，GiGPO 改优势的粒度，GIPO 改裁剪的形状。学法和前面一样，先问"GRPO 在什么情形下不够用"，再看改动：

```bash
python -m rl_algorithms_lab.llm_rl.train --algo dapo          # 也可以是 gspo / gigpo / gipo；加 --wandb 同步到 wandb
python -m rl_algorithms_lab.experiments.group_po              # 对比、GRPO 卡在哪、后继各自的坑（README 第 12 节）
```

- 读代码：`llm_rl/train.py` 开头的 `PRESETS`（每个后继相对 GRPO 改了哪些设置）→ `informative_groups`（动态采样）→ `step_advantages`（步级优势）→ `llm_rl/losses.py` 的 `policy_term`（四种代理目标只差每个 token 的梯度乘子）。
- 先预测再看 README 第 12 节的图：① 动态采样按训练步更快，按采样量呢？② 把 GSPO 论文的裁剪范围 (3e-4, 4e-4) 直接用在十几个 token 的回答上会怎样？③ 观测里混进无关细节后，GiGPO 的步级优势还剩多少？④ 高斯权重没有硬边界，步长大时每次更新的 KL 会怎样？
- 自测：为什么一组回答全对或全错时 GRPO 没有梯度？GSPO 的序列级比值为什么要开 |y| 次方？GiGPO 在单轮生成任务上为什么几乎等于 GRPO？PPO 的裁剪和 GIPO 的高斯权重，对"往回拉"的梯度处理有什么不同？

## 横向复盘：损失解剖

**目标**：学完各阶段后，把九种经典算法和 llm_rl 的四种算法放在一起看：损失由哪几项组成、每一项在训练中怎么变、哪些曲线能说明"学得好不好"、哪些不能。真实训练时你常常只盯着一条 loss 曲线——这一节练的就是看 loss 曲线不被骗。

```bash
python -m rl_algorithms_lab.experiments.loss_anatomy           # 20–40 秒，三张图：tabular / cartpole / llm
python -m rl_algorithms_lab.experiments.loss_anatomy --seed 1  # 换种子，看哪些现象是稳定的
```

表格算法直接调用 `tabular_train.train`（环境换成与 gymnasium 逐位一致的 numpy 版）；CartPole 四种算法是 numpy 版，结构、超参与记录的列名都与 torch 版一致；llm_rl 直接调用 `llm_rl.train.train`。每种算法的损失公式和 `train_updates.csv` 列名见 README 第 6 节"损失的各个组成部分"。

先在纸上预测，每题一句话：

1. 哪些算法的损失会随训练**变大**？为什么？
2. 哪个算法的某一项损失会严格降到 0？
3. PPO 的总损失里，策略项、价值项、熵项各有多大？
4. llm_rl 中 GRPO 的策略项大约是多少？无 baseline 的 REINFORCE 呢？

参考结果（种子 0；"前 10% → 后 10%"是训练最前、最后 10% 次更新的平均值，完整列表见运行输出）：

| 算法 | 组成部分 | 前 10% → 后 10% |
|---|---|---|
| DP | Bellman 残差 max\|TV−V\| | 第 1–6 次迭代依次为 1、0.99、…、0.951（= γ^(k−1)），第 7 次为 0 |
| MC | ½(G−Q)² / 目标 G / 估计 Q | 0.016 → 0.038（峰值 0.116，此时成功率 ≈ 0.40） / 0.045 → 0.95 / 0.037 → 0.76 |
| TD(0) | ½δ² / RMSE | 0.0010 → 0.0007 / 0.028 → 0.023 |
| SARSA | ½δ² | 0.0013 → 0.0033（峰值 0.019，此时 ε ≈ 0.42、成功率 ≈ 0.46） |
| Q-learning | ½δ² / γ·max Q(s',·) | 0.0018 → 1.5e-28 / 0.33 → 0.81 |
| DQN | Huber / y 的 bootstrap 项 / 梯度范数 | 0.069 → 0.59 / 2.4 → 46.4 / 0.35 → 3.2 |
| REINFORCE | 损失 / γᵗG 均值 / 梯度范数 | 191 → 2878 / 11.9 → 27.9 / 32 → 560 |
| PPO | 策略项 / 0.5·价值项 / −c·H | −0.010 → −0.007 / 35.6 → 0.0001 / −0.0066 → −0.0040 |
| TRPO | 实际 ΔL / 预测 gᵀΔ / KL / critic | 0.0207 → 0.0104 / 0.0208 → 0.0107 / 0.0079 → 0.0071 / 38.6 → 4e-5 |
| llm_rl REINFORCE | pg_loss / KL 项 / 熵 | −0.21 → −0.98 / 0.0011 → 0.011 / 1.33 → 0.21 |
| llm_rl GRPO | 总损失 / pg_loss / KL 项 | −0.0045 → +0.012 / −0.0056 → −0.0011 / 0.0011 → 0.013 |
| llm_rl PPO | pg_loss / 奖励中的 −β·KL / critic | −0.013 → −0.0056 / −0.006 → −0.049 / 0.061 → 0.0078 |

表中数字来自 x86_64 + numpy 2.5。CartPole 上的 PPO / TRPO 在训练后段对浮点细节敏感，换 CPU 或 numpy 版本会略有不同（Apple Silicon 的 Linux 虚拟机 + numpy 2.2.6 上：PPO 策略项末段 −0.003、精确 KL 0.003；TRPO 实际 ΔL 0.011、KL 0.008），其余各行逐位相同，下面的结论都不变。

怎么读：

1. **损失的数值跟着目标的尺度走**。DQN 的 y 从 ≈3 涨到 ≈47，|Q−y| 也从 0.18 涨到 0.73，Huber 损失自然变大；REINFORCE 的权重 γᵗG 和每回合项数都随回合变长而增大。这两条"越训越大"的损失，对应的回报都在上升（DQN 在 6 万步的预算内还没收敛，与 README 第 7 节一致）。
2. **先升后降的损失在追踪目标的方差**。MC 的 G 要么是 γᵏ（到达终点）、要么是 0（掉进洞），方差 ∝ p(1−p)，在成功率 0.4 附近损失达到峰值；SARSA 的峰值出现在 Q 值已拉开、ε 还有 0.42 时——a' 一旦探索到坏动作，目标就骤降。
3. **只有 Q-learning 的 TD 误差严格为 0**：环境确定、目标取 max，到达 Q* 后每次更新的 δ 都精确为 0（1.5e-28 是浮点误差）。SARSA 学的是 ε-greedy 策略自身的价值，目标里的 a' 是随机的；TD(0) 评估随机策略，目标同样随机。这两者即使到了收敛点也只有 E[δ] = 0，½δ² 不会消失。
4. **离策略算法的训练曲线显示的是行为策略**。Q-learning 的贪心策略在第 5 千步时就已经是 6 步到达的最优路径，Q(起点) 在 2 万步时收敛到 γ⁵ = 0.951；训练成功率却要到 7.9 万步才达到 0.9——拖后腿的是 ε-greedy 的探索，不是 Q 值。
5. **MC 的估计一直落后于目标**（0.76 vs 0.95）：样本均值对所有历史回报一视同仁，早期差策略的回报一直留在平均里。这是非平稳目标下"1/N 步长"的代价。
6. **PPO 的总损失几乎就是价值项**：训练初期价值项 35.6，策略项（优势标准化、每轮开始时 ρ=1，始终在 0 附近）和熵项都只有 −0.01 量级。判断策略在学，要看回报、KL、clip 比例和熵，而不是总损失。
7. **critic 损失趋于 0 ≠ critic 很准**。它衡量的是与自身 bootstrap 目标的一致性：CartPole 稳定撑满 500 步后，最后一批里所有状态的 V(s) 都在 99.7 附近（≈1/(1−γ)，种子 0 上最小与最大只差 0.08），回归目标几乎是常数。TD(0) 能用 RMSE 对照真值，是因为 FrozenLake 小到可以精确求解 V^π。
8. **策略梯度的"损失"是替代函数，数值本身没有意义**。llm_rl 的无 baseline REINFORCE 中优势就是奖励，pg_loss ≈ −平均奖励（−0.98 对应正确率 0.98）；RLOO / GRPO 的优势在组内中心化，pg_loss 始终 ≈ 0，但梯度不为 0。GRPO 后期总损失由负转正，是 KL 项（0.013）超过了 ≈0 的策略项，不是策略变差。
9. **TRPO 的一阶模型很准**：实际 ΔL 与预测 gᵀΔ 几乎重合，线搜索除一次外都接受满步长，KL 始终 ≤ 0.01。ΔL 随训练减半，因为策略接近最优后，同样的 KL 预算能换来的提升变小。
10. **梯度范数说明裁剪在不在起作用**：REINFORCE 的梯度范数在 20–930 之间，远大于上限 1，每一步都被裁剪；DQN 只有 0.8% 的更新超过上限 10。

**自测**
1. 把 CartPole 的奖励从 +1 改成 +0.1，DQN 的 Huber 损失和"|δ|>1 的比例"会怎样？这说明不同奖励尺度的任务之间能不能比较 loss？
2. 把 FrozenLake 改成会打滑（`is_slippery=True`），Q-learning 的 ½δ² 还能降到 0 吗？
3. PPO 的总损失下降了 99.9%，能说明策略变好了吗？如果总损失突然上升，第一步该查哪一项？
4. MC 的估计 Q 为什么落后于 G？改成常数步长 α 会怎样，代价是什么？
5. REINFORCE 每步都被裁剪到范数 1，优化器又是 Adam（本来就对梯度的整体缩放不敏感）。裁剪还改变了什么？
6. 在 verl 中训练 GRPO，`actor/pg_loss` 一直在 0 附近抖动、`actor/kl_loss` 稳定上升、`actor/entropy` 持续下降。哪些是正常现象？哪一个需要警惕？

<details><summary>提示</summary>

1. Q 和 y 约缩小 10 倍，|δ| 随之变小；几乎所有样本都落在 Huber 的二次区，损失约缩小 100 倍，"|δ|>1"的比例趋近 0（Huber 退化为 MSE）。loss 的绝对值依赖奖励尺度，不同任务、不同奖励设计之间不能直接比较。
2. 不能。s' 随机，即使 Q = Q*，单次更新的 δ 也不为 0，只有 E[δ] = 0；损失会停在由转移随机性决定的地板上，常数步长下 Q 也会持续抖动。
3. 不能，下降的几乎全是价值项。总损失突然上升时先看价值项（回报分布变了，例如回合突然变长），再看策略项、KL 和 clip 比例。
4. 样本均值给每个历史回报相同权重，早期差策略的回报拖低了均值。常数 α 按指数遗忘旧回报，能跟上当前策略，代价是估计永远带着与 α 成正比的噪声——这正是 TD(0) 的 RMSE 不收敛的原因。
5. Adam 只对**恒定**的整体缩放不敏感。这里每批的梯度范数在 20–930 间变化，不裁剪时大范数的那一批会主导一阶矩和二阶矩（β₂=0.999 要很久才忘掉），之后几步更新被压得很小；裁剪后每批对矩估计的贡献相同。
6. pg_loss ≈ 0 是组内中心化的必然结果；KL 上升说明策略在离开参考模型，只要速度可控就正常；熵持续下降是要警惕的信号——熵塌缩后组内回答趋同，零优势的组变多，学习信号随之变少。可以同时盯 clip 比例与正确率，必要时调 clip-higher 或加熵项。
</details>

---

## 毕业项目（选一个，做成可复现的小研究）

1. **DQN 诊断**：完成阶段 4 的挑战，用 ≥5 个种子写一页报告：哪个改动贡献最大，为什么。
2. **在 llm_rl 中实现一个新算法**：Dr.GRPO（去掉 std 归一化、按常数长度归一化）、DAPO 的 clip-higher（上下界不对称）与 dynamic sampling、或 REINFORCE++（全局优势归一化）。先写单测（梯度与数值梯度对比），再与 GRPO 在多个种子上对比。
3. **连续动作 PPO**：把 `models.py` 的 Categorical 换成对角高斯，在 Pendulum 上训练；处理动作边界和 log_std。
4. **你自己的环境**：把工作中的一个控制或仿真问题包装成 Gymnasium 环境（`reset` / `step` / `terminated` / `truncated`），先用随机策略和简单基线建立对照，再上 PPO。
5. **信任域进 llm_rl**：表格策略的 Fisher 是逐状态的 `diag π − ππᵀ`，自然梯度可以精确计算（不需要 CG）。实现一个"KL 约束版 GRPO"（组内优势 + TRPO 式步长与线搜索），与 PPO-clip 在多个种子上比较学习速度、KL(π‖π_ref) 和 clip / 回退比例；再试 PPO + target_kl 早停，看它离 TRPO 有多近。

研究的基本功和这里的练习一样：先预测、再控制变量、多个种子、诚实记录"没效果"的结果。

---

## 参考资料

- Sutton & Barto，《Reinforcement Learning: An Introduction》第 2 版：第 2–6 章对应阶段 0–3，第 9–10 章函数近似，第 13 章策略梯度
- OpenAI Spinning Up：策略梯度推导与 PPO、TRPO 实现说明
- Kakade，A Natural Policy Gradient（2001）；Schulman 等，Trust Region Policy Optimization（2015）
- Schulman 等，GAE（2015）与 PPO（2017）论文
- Mnih 等，DQN（2015）；van Hasselt 等，Double DQN（2016）
- John Schulman 博文 "Approximating KL Divergence"（k1/k2/k3）
- Shao 等，DeepSeekMath（GRPO 出处）；Ahmadian 等，"Back to Basics"（RLOO 用于 LLM）
- DAPO 与 "Understanding R1-Zero-Like Training"（Dr.GRPO）：损失聚合与长度偏差
- verl 文档中的 PPO / GRPO 配置说明
