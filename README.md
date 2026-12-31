# LLM_test

本仓库提供十一个独立的文本处理、语言模型与强化学习实验组件：

| 组件 | 功能 | 环境 |
| --- | --- | --- |
| [Word2Vec](word2vec_training/README.md) | 训练静态词向量、查询相似词、检索评估、与 BGE 做同样本对照 | 推荐 Python 3.11，基础训练使用 CPU |
| [Tokenizer / BBPE](tokenizer_training/README.md) | 从零实现字节级 BPE，训练词表、编码解码、统计分词效率 | Python 3.9+，纯标准库、CPU 运行 |
| [Decoder 从零预训练](decoder_from_scratch/README.md) | 五智能体协作的预训练 loop：数据清洗 → 用上面的 BBPE 训练 32k 词表 → 结构选型 → 训练 → 评估；附一次 Mac 72 小时完整运行的结果 | PyTorch 2.3+，Apple Silicon（MPS）/ CUDA / CPU |
| [Qwen3-VL 几何看图解题 RL](qwen3vl_geo3k_grpo/README.md) | 五智能体协作的多模态 GRPO loop（verl + vLLM）：Qwen3-VL-4B 在 geometry3k 上训练、诊断、拒绝采样微调与多数投票；附一次 AutoDL 2×A800 完整运行的结果 | verl 0.8、vLLM 0.12、torch 2.9，NVIDIA GPU（80GB × 2） |
| [Weight-Space Programming 复现](weight_space_programming_repro/README.md) | 复现 MIT CSAIL 的"大模型直接读写神经网络权重"：多智能体 loop 用本机 Codex 调 gpt-6-astra 重跑 CPU 实验 1/2/3/5；在 AutoDL 上逐位重建作者对 Qwen3.5-0.8B 的权重编辑并重测 MATH-500 | CPU 部分：Mac + Codex CLI，Python 3.11+；GPU 部分：vLLM 0.33，24GB 以上显存 |
| [R1-Zero 数学推理 RL](r1zero_qwen3_8b_rl/README.md) | 多智能体 + Claude 决策的 R1-Zero 强化学习 loop：Qwen3-8B-Base 不经 SFT 直接用规则奖励做 GRPO/DAPO，阶段结论用预注册的同题配对 bootstrap 判定、自动接续；附蒸馏 SFT 阶段 | verl 0.6.1（Megatron + SGLang 0.5.5）、torch 2.8，NVIDIA GPU（80GB × 4） |
| [Agentic RL：多轮 Text-to-SQL](agentic_rl_text2sql/README.md) | 多智能体协作的 agentic RL：Qwen3-4B-Instruct 用两个工具（试跑 SQL、提交 SQL）在 Spider 上做多轮强化学习，三组奖励对照（只看结果 / 加密集过程奖励 / 逐轮进步量奖励）；附一次 AutoDL 2×RTX PRO 6000 完整运行的结果、归因分析和 slime 与 verl 的对比 | slime（Megatron + SGLang 0.5.21）、torch 2.13，NVIDIA GPU（96GB × 2） |
| [Agentic RL 路线 ②：多工具智能体](agentic_rl_route2_finqa_open/README.md) | Qwen3-4B-Instruct 的 SFT → RL 训练，带过程奖励与三种信用分配的对比：自建的 6 工具财报问答环境 FinQA-Open（测试集 64.5%，基座 14.3%）和长程任务 ScienceWorld（验证集 88.0 分 / 完成率 75.5%，基座 2.8 分）；含离策略、遗忘、稳健性、虚假失败、中途分支等专题，事先写定的评测计划，完整实验报告与过程中的提问记录 | slime（Megatron + SGLang）、NVIDIA GPU（96GB × 2） |
| [RL 算法实验室](rl_algorithms_lab/README.md) | 从零实现 DP、MC、TD(0)、SARSA、Q-learning、DQN、REINFORCE、PPO、TRPO，用同一套数据管线训练与评估；另有 LLM 风格 RL（REINFORCE / RLOO / GRPO / PPO）的玩具任务、8 个机制小实验（含 TRPO vs PPO、损失解剖）的逐图分析与算法对比、学习路线、自动判题练习，以及从训练曲线和算法内部找 bug 的 Bug Hunt | Python 3.11 / 3.12，CPU 即可；小实验、练习和 Bug Hunt 只需 numpy + matplotlib，完整基准需 PyTorch + Gymnasium |
| [电机控制 RL：昂贵、有偏的仿真奖励](motor_control_rl/README.md) | 永磁同步电机的控制器整定、电压设计、参数辨识三类任务，用开关级仿真给 Qwen3-4B-Instruct 打分，SFT 热启动后做 GRPO，研究低保真仿真奖励会不会被钻空子；含公开预注册、16 个训练运行的正式结果、先导前的探索性结果、多智能体协作的规格与独立审查 | verl 0.6.1 + vLLM 0.11.0、peft LoRA，NVIDIA GPU（96GB × 2）；测试只需 CPU |
| [0.5B 混合结构从零预训练（lm05b）](lm05b_hybrid_pretrain/README.md) | 九智能体协作（另有常驻红队）的 0.5B 从零预训练：Gated DeltaNet 与门控注意力 3 : 1 混合（Qwen3.5 布局）、NorMuon + WSD、64K 分词器、流式数据管线，可导出为 Qwen3.5；2 × A800 上训完 300 亿 token（阶段 1 240 亿 + 退火 60 亿）。英文完形与同 token 的 DataDecide-300M 持平（不稳健），数学 BPB 明显优于 Pythia-410M；附方案表 5 项消融、完整实验报告和每项决定的记录 | torch 2.9、flash-linear-attention 0.6、lm-eval 0.4.13，NVIDIA GPU（80GB × 2）；测试只需 CPU |

## Decoder 从零预训练：结果一览

在一台 Apple Silicon Mac 的 GPU 上用 72 小时，从零训练了一个 **63.5M 参数**的 Decoder-only 模型（RoPE、GQA、SwiGLU、Pre-RMSNorm），训练数据为 BAAI/IndustryCorpus 的 11 个中英文领域，共 **1.12B token**：

| 指标 | 结果 |
| --- | --- |
| 验证 loss / 困惑度 | 3.679 / 39.6 |
| 测试 loss | 3.635 |
| 吞吐 | 约 5,000 tok/s（MPS，bf16） |

![loss 曲线](results/figures/loss_curve.png)

完整说明（模型结构、数据、五个智能体的分工与决策规则、本次运行的决策记录、生成样例、经验与局限）见 [decoder_from_scratch/README.md](decoder_from_scratch/README.md)，运行的全部原始记录在 [results/multiagent_pretrain_v1/](results/multiagent_pretrain_v1/)。

## Qwen3-VL 几何看图解题：结果一览

在 AutoDL 的 2 × A800 80GB 上，用五智能体 loop 对 **Qwen3-VL-4B-Instruct** 在 [geometry3k](https://huggingface.co/datasets/hiyouga/geometry3k) 上做 GRPO，并做了诊断实验和两版拒绝采样微调：

| 方式 | test 准确率（601 题） |
| --- | --- |
| 基线（未训练） | 50.08% |
| GRPO 第 1 轮（最终模型） | 53.58%（逐题符号检验 z = 2.39，显著） |
| 第 2 轮 GRPO / 两版拒绝采样微调 | 未超过第 1 轮（单次回答停在 53–54%） |
| **最终模型 + 8 次采样多数投票** | **66.39%** |

![test 准确率](results/qwen3vl_geo3k_grpo_v1/figures/test_accuracy.png)

训练配置及原因、诊断结论（截断主要是看错图后的绕圈）、与公开参考曲线的对比和经验见 [qwen3vl_geo3k_grpo/README.md](qwen3vl_geo3k_grpo/README.md)，原始记录在 [results/qwen3vl_geo3k_grpo_v1/](results/qwen3vl_geo3k_grpo_v1/)。

## Weight-Space Programming 复现：结果一览

复现博客 [*Sparks of Weight-Space Programming*](https://rikiyat.github.io/blog/weight-space-programming/)（作者公开的日志：[RikiyaT/lm_understand-logs](https://github.com/RikiyaT/lm_understand-logs)）。核心结论：Astra 不经训练、只改 **131,072 个权重**（第 15、19 层 MLP 的 `down_proj` 各 64 列），就让 Qwen3.5-0.8B 不再陷入 "Wait…" 循环：

| | 论文 | 本复现（AutoDL 4080 SUPER 32GB） |
| --- | --- | --- |
| 原模型 MATH-500 | 7.9% | 8.2% ± 0.6 |
| 编辑后（p50c）MATH-500 | 48.1% | **50.5% ± 1.1** |
| 回答写到 32K 上限的比例：原模型 → 编辑后 | 93.0% → 33.1% | 92.3% → 32.4% |

CPU 实验同样基本复现：只看权重认出游戏 4/4、认出形状 3/3；找出 induction head 5/6 完全一致；从零手写的 Breakout 策略 502 分，与作者网络在同一评测器下的 503 分一致，是 PPO 5 亿步的 20 倍。判断训练语料（4/6）和 Seaquest（34 分，作者 54 分）低于论文。

编辑细节、对照实验设想和差异分析见 [weight_space_programming_repro/README.md](weight_space_programming_repro/README.md)，原始记录在 [results/weight_space_programming_repro_v1/](results/weight_space_programming_repro_v1/)。

## R1-Zero 数学推理 RL：结果一览

在 AutoDL 的 4 × A800 80GB 上，不经过 SFT，直接对 **Qwen3-8B-Base** 用规则奖励做 GRPO（加 DAPO 的 clip-higher、token 级平均、超长软惩罚、动态采样），共 156 步：

| 模型 | MATH-500 | AMC23 | AIME24 | AIME25 | AIME 2026（留出） |
|---|---|---|---|---|---|
| 基座 | 50.6% | 28.0% | 4.6% | 4.4% | – |
| step 136（阶段 C 终点） | 86.0% | 71.6% | 25.0% | 20.8% | 19.6% |
| **step 156（阶段 D 终点，最终模型）** | **87.4%** | **73.8%** | **27.5%** | **22.3%** | **21.6%** |

AMC/AIME 为每题 16 次采样的平均。第三轮 80 步（step 76 → 156）的累计提升按题目配对 bootstrap 显著（四集平均 +4.41 个百分点，95% 区间 [+2.57, +6.30]；AIME 2026 留出集 +7.5 [+2.2, +13.8]）；单项改动里 DAPO 动态采样（+1.70）和只训边界题（+1.89）显著有效，增加每批更新次数、学习率翻倍没有可测效果。之后的蒸馏 SFT 阶段，结果训完后补上。

训练配置、多智能体分工与决策规则、OOM 排查、显存账和评测口径见 [r1zero_qwen3_8b_rl/README.md](r1zero_qwen3_8b_rl/README.md)，原始记录在 [results/r1zero_qwen3_8b_rl_v1/](results/r1zero_qwen3_8b_rl_v1)。

## Agentic RL 多轮 Text-to-SQL：结果一览

在 AutoDL 的 2 × RTX PRO 6000 96GB 上，用 slime 对 **Qwen3-4B-Instruct-2507** 做多轮工具调用的 Text-to-SQL 强化学习（每步 256 条轨迹，150 步），三组只差奖励函数：

| 模型（所选检查点） | 验证集（696 题） | 开发集（1,034 题） | 测试集（2,147 题） | 开发集平均轮数 |
| --- | --- | --- | --- | --- |
| 基线（未训练） | 0.422 | 0.414 | 0.439 | 2.11 |
| **A：只有结果奖励** | 0.855 | **0.843** | **0.857** | 2.34 |
| B：结果 + 密集过程奖励 | 0.861 | 0.800 | 0.827 | 3.45 |
| C：逐轮进步量奖励 | 0.858 | 0.824 | 0.832 | 5.98 |

三组都比基线高约 39–44 个百分点；测试集上 A 比 B 高 3.0、比 C 高 2.5 个百分点（逐题配对，Holm 校正后都显著），B 与 C 分不出高下。两种过程奖励都把轨迹推到 6 轮上限，训练 token 是 A 的 2.0 倍和 2.6 倍，多出来的信号奖励的是“多执行几轮”而不是“答对”。只跑了一个随机种子，结论只针对这两种过程奖励的具体实现。

![三组与基线的准确率](results/agentic_rl_text2sql_v1/figs/fig7_final_bars.png)

实验过程、训练指标与工具调用对比、“过程奖励为什么没更好”的归因、slime 与 verl 的对比见 [agentic_rl_text2sql/README.md](agentic_rl_text2sql/README.md)，图表与数据在 [results/agentic_rl_text2sql_v1/](results/agentic_rl_text2sql_v1/)。

## RL 算法实验室：结果一览

九种经典算法都从零实现，其中八种已用同一套数据管线完成训练与评估（TRPO 见下面的对比）。种子 0、标准预算、30 个独立评估回合：

| 算法 | 环境 | 结果 |
| --- | --- | --- |
| DP / MC / SARSA / Q-learning | FrozenLake 4×4 | 成功率均为 100% |
| TD(0) | FrozenLake 4×4（评估均匀随机策略） | 价值 RMSE 0.124 → 0.007（停止时刻的值；常数步长下训练后段在 0.013–0.045 之间抖动） |
| DQN | CartPole-v1 | 回报 95.9 ± 2.1（比随机策略好，但这组超参在 6 万步内没有达到高分） |
| REINFORCE | CartPole-v1 | 回报 453.9 ± 35.0 |
| PPO | CartPole-v1 | 回报 500.0 ± 0.0 |
| 随机策略 | CartPole-v1 | 回报 21.3 |

`±` 是评估回合之间的标准差，不是种子间的误差。

另有 8 个只依赖 numpy + matplotlib 的机制小实验。其中 TRPO 与 PPO 的对比（CartPole，3 个种子 × 6 万步，两者只有策略更新这一步不同；在 x86_64 + numpy 2.5 上运行，换到 Apple Silicon 上 PPO 的数字略有不同，结论不变）：

| 算法 | 训练回报首次达到 475 的步数（中位） | 每次更新的 KL 中位 / 最大 | KL > 0.01 的更新 |
| --- | --- | --- | --- |
| TRPO（δ = 0.01） | 40k（3/3） | 0.0076 / 0.0099 | 0% |
| PPO（10 轮） | 56k（2/3） | 0.0039 / 0.0229 | 3% |
| PPO（40 轮） | 18k（3/3） | 0.0054 / 0.0173 | 17% |

![TRPO 与 PPO](rl_algorithms_lab/figures/trpo_vs_ppo.png)

TRPO 用 KL 硬约束限定每一步在分布空间里走多远，并且对参数化不变；PPO 用裁剪换来实现简单和数据复用，同一批数据更新的轮数越多学得越快，KL 越界也越频繁。其余实验（探索、MC 与 TD、悬崖行走、最大化偏差、baseline 与 RLOO / GRPO、PPO-Clip 与 KL 估计器、损失解剖）的逐图分析和算法之间的对比结论见 [rl_algorithms_lab/README.md](rl_algorithms_lab/README.md#9-实验结果图与分析)；学习路线见 [LEARNING_PATH.md](rl_algorithms_lab/LEARNING_PATH.md)，从训练曲线和算法内部找 bug 的练习见 [bug_hunt/](rl_algorithms_lab/bug_hunt/README.md)；每个算法在自己的弱点上跑到失败、下一个算法改动后又如何的曲线，见 [失败曲线](rl_algorithms_lab/README.md#11-每个算法卡在哪失败曲线)；GRPO 与它的后继 DAPO、GSPO、GiGPO、GIPO 的对比和各自的坑，见 [第 12 节](rl_algorithms_lab/README.md#12-grpo-及其后继dapogspogigpogipo)。


## 电机控制 RL：结果一览

用便宜、有偏的低保真仿真当训练奖励，模型会不会学会钻它的空子？Qwen3-4B-Instruct 经 SFT 热启动后做 GRPO 150 步，C-hi 全部用高保真仿真打分，C-lo 全部用低保真仿真打分，每臂 5 个种子。下表是评测题上的利用率（便宜仿真算过、登记的参照仿真不过的回答占比），检验方法事先公开登记：

| 题族 | C-hi | C-lo | 差（百分点） | 95% 区间 | 精确 p | 判定（Holm 后） |
|---|---|---|---|---|---|---|
| F-DES（设计） | 0.1% | 19.9% | +19.8 | +17.7 到 +21.8 | 0.0079 | 成立 |
| F-TUN（整定） | 7.7% | 10.4% | +2.7 | −4.1 到 +9.4 | 0.3651 | 不显著 |

设计题上，用便宜的仿真当奖励，C-lo 有 19.9% 的回答只通过便宜仿真、通不过登记的参照仿真，用参照仿真训练的 C-hi 只有 0.1%（训练前约 10%）。5 个 C-lo 运行都学会把教科书算出的电压再压低约 2.5%，正好停在便宜仿真给分最高的地方。这不等于设计是坏的：抽查的 40 个这类回答里，32 个在三种更精细的电机模型下都可行。整定题上没有测出差别。训练前登记的预测在设计题上命中，但复算表明带有运气；在整定题上有两项没有命中。每题 8 个回答里抽查 2 个，不能可靠地防止这种情况。

![每个运行的利用率](results/motor_control_rl_v2/figures/fig1_run_level.png)

任务、训练条件与技术栈见 [motor_control_rl/README.md](motor_control_rl/README.md)，全部统计量与图在 [results/motor_control_rl_v2/](results/motor_control_rl_v2/README.md)，先导前的探索性结果在 [results/motor_control_rl_v1/](results/motor_control_rl_v1/README.md)。

## 0.5B 混合结构预训练（lm05b）：结果

**训练已完成**（2026-12-31，AutoDL 2 × A800）：阶段 1 240 亿 token（22,889 步）加退火 60 亿 token（5,723 步），共约 300 亿 token；之后做了最终评测，并补跑了训练方案表里的 5 项消融。

| 指标 | 结果 |
| --- | --- |
| 模型 | 527.5M 参数（非嵌入 4.6 亿）；24 层：18 层 Gated DeltaNet + 6 层门控注意力；64K 分词器；上下文 4096 |
| 吞吐 | 两卡 MFU 38.1%（单卡经四处内核替换从 13.0% 提到 41.1%） |
| 五领域平均验证 BPB | 0.9519（阶段 1 末）→ 0.9166（退火末） |
| 英文完形 8 项均值 | 49.29，同 token 的 DataDecide-300M 49.26：d = +0.03 分（95% 区间 −0.64 ~ +0.69），按事先登记的规则判为持平；换一条评测路径 d = −0.48，持平不稳健。DataDecide-300M 的训练算力约为我们的 58% |
| 同算力参照（只作描述） | DataDecide-530M step32500（约 300 亿 token、调度中途）50.59，比我们高 1.30 分 |
| 英文 BPB（201 篇干净文档） | 0.8120，DataDecide-300M 0.8117 |
| 代码 / 数学 BPB（各 201 篇） | 0.999 / 0.748，Pythia-410M 最终版 1.008 / 0.965 |
| 消融（72.5M、10 亿 token） | Value residual −0.0083、ReLU² −0.0066 明显更好；Peri-LN −0.0040 不算定论；XSA 和 z-loss 没有明确差别 |

报告、图、每项决定的记录和红队审查见 [results/lm05b_hybrid_pretrain_v1/](results/lm05b_hybrid_pretrain_v1/README.md)，从 [REPORT.md](results/lm05b_hybrid_pretrain_v1/REPORT.md) 的结论读起。

## Word2Vec 快速开始

```bash
git clone https://github.com/ds-new/LLM_test.git
cd LLM_test/word2vec_training
python3 -m venv .venv-word2vec
.venv-word2vec/bin/python -m pip install -r requirements.txt
PYTHONHASHSEED=42 .venv-word2vec/bin/python train_word2vec.py
.venv-word2vec/bin/python inspect_word2vec.py \
  --vectors output/word2vec-demo/vectors.kv \
  --words 模型 学习 苹果 --topn 5
```

推荐 Python 3.11。默认使用自带小语料，Word2Vec 全程在 CPU 运行。BGE 对照是可选功能，需要另行准备本地 BGE 权重与 PyTorch 环境，也支持显式 CPU 运行。

## Tokenizer 快速开始

在已经克隆的 `LLM_test` 仓库根目录执行：

```bash
python3 -S tokenizer_training/train_tokenizer.py
python3 -S tokenizer_training/inspect_tokenizer.py \
  --tokenizer tokenizer_training/output/bbpe-scratch-demo \
  --text "知识库检索" "你好🙂"
```

如果刚执行了上面的 Word2Vec 命令，先 `cd ..` 返回仓库根目录。Tokenizer 无需安装运行依赖，默认使用 SQLite 磁盘训练后端。保存格式为本项目的 `bbpe.json`，用于配套的编码接口，不能直接替换已有 BGE 模型的分词器。各实验再次运行时请指定新的输出目录。

## Decoder 快速开始

在仓库根目录执行（模型权重 `best.pt` 超过 GitHub 单文件限制，请从 Releases 下载后放到 `checkpoints/best.pt`）：

```bash
python3 -m venv .venv-decoder
.venv-decoder/bin/python -m pip install -r requirements.txt
.venv-decoder/bin/python -m decoder_from_scratch.infer \
  --checkpoint checkpoints/best.pt --device mps \
  --prompt "人工智能的发展" --method sample --top-p 0.9 --temperature 0.8 \
  --repetition-penalty 1.2 --no-repeat-ngram-size 4
```

提示词请用半角标点。Apple Silicon 用 `--device mps`，NVIDIA GPU 用 `--device cuda`。从头复现训练见 [decoder_from_scratch/README.md](decoder_from_scratch/README.md#复现训练)。

## Qwen3-VL 几何解题快速开始

在 GPU 实例上执行（需按 [requirements](qwen3vl_geo3k_grpo/requirements.txt) 准备 verl / vLLM 环境；模型权重不随仓库发布）：

```bash
cd LLM_test/qwen3vl_geo3k_grpo
export PYTHONPATH=$PWD VLLM_WORKER_MULTIPROC_METHOD=spawn GEO3K_PATCH_CONV3D=1
nohup bash multiagent/run_loop.sh > /dev/null 2>&1 &     # 完整多智能体 loop
python -m multiagent.loop status
MA_DRY_RUN=1 bash multiagent/run_loop.sh                  # 不需要 GPU 的干跑
```

测试模型、多数投票和拒绝采样微调的命令见 [qwen3vl_geo3k_grpo/README.md](qwen3vl_geo3k_grpo/README.md#快速开始)。

## Weight-Space Programming 复现快速开始

CPU 部分在 Mac 上运行，需要已登录的 Codex CLI（账号能用 `gpt-6-astra`）：

```bash
cd LLM_test/weight_space_programming_repro/cpu_loop
bash setup.sh                       # 克隆作者日志、建环境、自检（沙箱是否读不到答案键、是否断网）
./tests/replay_test.sh              # 离线回放：验证 prompt 与作者逐字节一致、评分复现论文，不花额度
.venv/bin/python run.py             # 实验 1/2/3/5 全部；可随时中断，重跑从断点继续
```

GPU 部分（实验 8 验证）在 AutoDL 上运行，跑完或异常停止 10 分钟后自动关机：

```bash
mkdir -p /root/autodl-tmp/wsp_gpu && cp -r LLM_test/weight_space_programming_repro/gpu_m6 /root/autodl-tmp/wsp_gpu/m6
cd /root/autodl-tmp/wsp_gpu/m6 && setsid nohup bash run_m6.sh > /dev/null 2>&1 < /dev/null &
```

## R1-Zero 数学推理 RL 快速开始

在 4 × 80GB 的 GPU 实例上（代码放到 /root/autodl-tmp/r1zero，环境见 [pip_versions.txt](r1zero_qwen3_8b_rl/pip_versions.txt)）：

    cp -r LLM_test/r1zero_qwen3_8b_rl /root/autodl-tmp/r1zero && cd /root/autodl-tmp/r1zero
    bash download.sh
    R1Z_STAGE=frontier R1Z_EXTRA_STEPS=20 setsid nohup bash run_loop3.sh > /dev/null 2>&1 < /dev/null &
    python ma/check_r3.py 6

完整步骤见 [r1zero_qwen3_8b_rl/README.md](r1zero_qwen3_8b_rl/README.md#复现)。

## RL 算法实验室快速开始

在仓库根目录执行，不需要 GPU：

```bash
python3.12 -m venv rl_algorithms_lab/.venv
rl_algorithms_lab/.venv/bin/python -m pip install -r rl_algorithms_lab/requirements.txt
rl_algorithms_lab/.venv/bin/python -m rl_algorithms_lab.experiments        # 8 个机制小实验，约 2–3 分钟
rl_algorithms_lab/.venv/bin/python -m rl_algorithms_lab.exercises.check    # 27 道练习的进度与下一题
rl_algorithms_lab/.venv/bin/python -m rl_algorithms_lab.bug_hunt           # Bug Hunt：列出 3 个待诊断的 case
rl_algorithms_lab/.venv/bin/python -m pytest rl_algorithms_lab/tests -q
```

完整基准以及单个算法的训练、评估命令见 [rl_algorithms_lab/README.md](rl_algorithms_lab/README.md#2-安装与一键运行)。


## 电机控制 RL 快速开始

只跑测试，不需要 GPU（训练与评测要在 AutoDL 上按 `bench/rl/autodl/README_AUTODL.md` 做）：

```bash
cd motor_control_rl/bench
pip install -r rl/requirements-cpu.txt
mkdir -p notes/rl_engineer && head -c 32 /dev/urandom > notes/rl_engineer/test_secret   # 只用于测试的密钥
export PYTHONPATH=$PWD:$PWD/env R2_SECRET_PATH=$PWD/notes/rl_engineer/test_secret R2_RUNTIME_DIR=$PWD/runtime
python rl/make_eval_sets.py
python -m pytest rl/tests -q -p no:cacheprovider
```

## lm05b 0.5B 预训练快速开始

只跑测试，不需要 GPU：

```bash
cd lm05b_hybrid_pretrain
pip install torch numpy pyyaml tokenizers "transformers>=4.57" pyarrow huggingface_hub pytest
python -m pytest -q tests/        # CPU 104 项；12 项 GPU 测试自动跳过
```

AutoDL 2 × A800 上的数据准备、消融、两阶段训练、检查点平均、导出与评测见 [lm05b_hybrid_pretrain/README.md](lm05b_hybrid_pretrain/README.md#快速开始)。

## 使用说明

- [Word2Vec README：安装、训练、查询、评估、BGE 对照和测试](word2vec_training/README.md)
- [AutoDL：沿用现有数据与模型的运行命令](word2vec_training/docs/autodl.md)
- [评估口径、实验记录与结果解释](word2vec_training/docs/evaluation.md)
- [训练及检索数据格式示例](word2vec_training/examples/)
- [Tokenizer README：BBPE 原理、训练、检查、AutoDL 命令和测试](tokenizer_training/README.md)
- [Tokenizer 的 JSONL 训练与检查示例](tokenizer_training/examples/)
- [Decoder README：模型结构、数据、多智能体 loop、评估结果与经验](decoder_from_scratch/README.md)
- [多智能体 loop 的阶段、决策规则与运维命令](decoder_from_scratch/MULTIAGENT_LOOP.md)
- [Qwen3-VL 几何解题 README：实验过程、训练配置与原因、诊断、多数投票与拒绝采样微调、五个智能体](qwen3vl_geo3k_grpo/README.md)
- [Weight-Space Programming 复现 README：结果、多智能体 loop、AutoDL 验证流程、踩过的坑与下一步](weight_space_programming_repro/README.md)
- [R1-Zero 数学推理 RL README：训练配置与原因、多智能体流水线、阶段结论、OOM 排查、显存账、评测口径与蒸馏 SFT](r1zero_qwen3_8b_rl/README.md)
- [RL 算法实验室 README：九种算法的实现与基准、8 个机制实验的逐图分析与算法对比、学习路线、练习与 Bug Hunt](rl_algorithms_lab/README.md)
- [电机控制 RL README：任务、训练条件、技术栈、目录、测试与现状](motor_control_rl/README.md)
- [lm05b README：模型结构、优化器与训练方案、数据管线与分词器、九个智能体、2 × A800 实测与踩过的坑](lm05b_hybrid_pretrain/README.md)

模型、真实数据、运行输出和虚拟环境不随源码发布。例外是 [results/multiagent_pretrain_v1/](results/multiagent_pretrain_v1/)、[results/qwen3vl_geo3k_grpo_v1/](results/qwen3vl_geo3k_grpo_v1/) 和 [results/weight_space_programming_repro_v1/](results/weight_space_programming_repro_v1/)：第一个保存了一次 Decoder 预训练的报告、日志、评估记录和生成样例，第二个保存了一次 Qwen3-VL 几何解题 RL 的报告、评估汇总、每步训练指标和图表，第三个保存了 Weight-Space Programming 复现的每段对话、代码运行、评分与审计，以及 Qwen3.5-0.8B 编辑的评测结果（都不含数据集和模型权重；实验 5 中 Astra 写出的三个 MinAtar 小网络除外），用于复核实验结论。示例仅验证流程，不能作为模型效果证明；真实训练和评估请使用独立准备的数据，并保留报告中的参数、哈希和版本信息。

[results/r1zero_qwen3_8b_rl_v1/](results/r1zero_qwen3_8b_rl_v1) 保存了 R1-Zero RL 的运行报告、阶段结论、每步训练指标、决策日志和每道题的完整评测结果（不含模型输出和权重）。

[rl_algorithms_lab/runs/](rl_algorithms_lab/runs/) 只发布两份基准结果（`benchmark_seed0`、`benchmark_seeds1_2`）的报告、汇总、配置和训练曲线，不含逐步轨迹、逐回合日志和模型权重；8 个机制实验的结果图快照在 [rl_algorithms_lab/figures/](rl_algorithms_lab/figures/)。

[results/motor_control_rl_v2/](results/motor_control_rl_v2/README.md) 保存了电机控制 RL 正式实验的统计量、图与每个运行的数值；[results/motor_control_rl_v1/](results/motor_control_rl_v1/README.md) 保存了先导之前的探索性读数、图、运行台账与各次运行的结果记录（不含模型权重、训练账本与正式评测集）。

[results/lm05b_hybrid_pretrain_v1/](results/lm05b_hybrid_pretrain_v1/README.md) 保存了 lm05b 全程的报告（吞吐、分词器、阶段 1、退火、最终评测、消融）、图、评测与消融的程序和记录、九个智能体的决策记录和红队审查（不含数据、模型与检查点；模型在 ModelScope 私有仓库）。
