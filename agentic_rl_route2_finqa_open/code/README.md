# 代码目录说明

训练框架是 slime（SGLang 推理 + Megatron 训练）；这里是在它之上写的环境、奖励、信用分配、数据构建、启动脚本和各轮实验的任务链。所有启动脚本都支持 `DRY=1` 只打印不执行。

| 目录 | 内容 |
|---|---|
| `finrl_v11/` | FinQA-Open 环境：六个工具、判分、奖励、三种信用分配的接入、SFT 与 RL 的启动脚本、评测脚本（冻结版，带 md5 清单） |
| `finrl_fault/` | 评测时的环境扰动：工具超时、工具返回里夹带指令、工具改名 |
| `finrl_stale/` | 离策略实验：采样权重每 K 步同步一次的训练入口 |
| `finrl_rob/` | 训练时的工具故障与重试示范 |
| `finrl_full/` | 大 SFT 的数据构建（留出题、混合局长、通用题、纠正示范） |
| `algo_sqlrl2/` | 按步信用分配的实现（`stepcredit.py`）和把逐 token 功劳送进训练端的接口（`step_slime.py`） |
| `bench/` | 通用能力检查（GSM8K、MMLU）与通用题回放 |
| `swrl/` | ScienceWorld 适配：环境池服务、把文字命令包成工具调用、奖励（v1 – v3）、示范混入、虚假失败、中途分支与两级功劳、SFT 与 RL 的启动脚本、评测脚本；`tests/` 是用假环境跑的单元测试 |
| `scripts/` | 各轮实验的任务链脚本（排队、试跑检查、评测、配对比较、检查点清理）和分析脚本 |
| `patches_up20/` | 一次较大改动的补丁留档 |
| `MD5_SW*.txt` | ScienceWorld 代码各版本的 md5 清单 |

## ScienceWorld 代码里的开关

| 环境变量 | 作用 | 用在哪一轮 |
|---|---|---|
| `SW_REWARD=v1 / v2 / v3` | v1 只看最终分；v2 进度分加完成奖励；v3 在 v2 上答错扣 0.2 分 | 第五轮用 v2，第六轮起用 v3 |
| `CREDIT=traj / step / branch` | 按局分配；按步分配；中途分支的两级功劳 | — |
| `SW_DEMO_FILE`、`SW_DEMO_SLOT` | RL 时每题留一条位置回放示范 | 第八轮 |
| `SW_FAULT_P`、`SW_FAULT_P_EVAL` | 训练 / 评测时动作返回虚假失败的比例 | 实验一及其改进版 |
| `SW_BRANCH=1 / 2` | 1：同题 8 条共享开局、开局不训练；2：一半从头、一半分支，开局也训练 | 实验二及其改进版 |

## 任务链脚本与实验的对应

| 脚本 | 实验 |
|---|---|
| `scripts/stage6_chain.sh` | ScienceWorld 第六轮（均衡 + 扣分），全程最好的模型出自这里 |
| `scripts/stage7_chain.sh`、`stage8_chain.sh` | 第七轮（换 SFT 数据）、第八轮（混入示范） |
| `scripts/stage9_chain.sh` | 第六轮续训 40 步 |
| `scripts/stage10_chain.sh`、`stage13_chain.sh` | 虚假失败 10% 与 5% |
| `scripts/stage11_chain.sh`、`stage14_chain.sh` | 中途分支第一版与改进版 |
| `scripts/stage12_chain.sh` | 第六轮配置重训 100 步 |
| `scripts/stage4*_chain.sh` | FinQA 第四轮：大 SFT、留出题 RL、改进版与对照 |
| `scripts/stage5*_chain.sh` | ScienceWorld 的 SFT 与第五轮 RL |
| `scripts/sw_pair2.py`、`paired_cmp.py` | 逐局 / 逐题配对比较与自助法区间 |
| `scripts/sw_fault_stats.py`、`sw_branch_stats.py`、`sw_branch2_stats.py` | 重试比例、分支的机制读数 |

每次实验实际用的完整命令在 `results/runs/<名字>/command.txt`，结果行在 `results/main_status.txt`。
