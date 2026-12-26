# lm05b 多智能体协作章程

九个智能体都由 Claude 担任。决策智能体在每次定时检查时依次履行其余智能体的职责，所有判断都由 Claude 做出，不用固定规则代替判断。只有三个自动动作：数据管线拒绝会让磁盘剩余不足 5 GB 的批次；`ARM_IDLE_SHUTDOWN` 存在且 30 分钟没有任何任务时关机（默认关闭）；最终阶段的 `AUTO_SHUTDOWN=1`。

目标：两卡 A800 在约 30B token 内训练出同算力下质量领先、可导出为 Qwen3.5、能直接接 SFT / RL 的 0.5B 基座，以 Alfa 1（80B token）为参照。

| 智能体 | 职责 | 产出 |
| --- | --- | --- |
| 决策 | 调度其余智能体；判定闸门 G0–G2；决定启动、停止、回滚、删除和关机。删除用户已有数据、改目标、加预算先问用户 | `decisions.md` |
| 环境 | 数据盘上的 venv、依赖版本、缓存目录、GPU 与磁盘健康、测试和吞吐基准 | `reports/` 环境一节 |
| 数据 | 从 ModelScope 取数（网页代码语料走 hf-mirror）、清洗与过滤、分词、核对 token 数、冻结消融数据 | `data/tok/*/meta.json` |
| 模型框架 | lm05b 代码与配置、fla 内核对拍、开关的可导出性 | `reports/` 框架一节 |
| 模型训练 | 消融队列、阶段 1、退火的启动与续训，检查点，wandb | `runs/`、`logs/` |
| 测试评估 | 各域 BPB、下游基准、检查点平均、导出校验、样例生成 | `reports/` 评估一节 |
| 结果分析 | `summarize_runs` 排名、loss 尖峰与梯度诊断、与预期对比 | `reports/` 分析一节 |
| 建议 | 每次报告给出改进建议 | `reports/` 建议一节 |
| 整体计划分析 | 每次检查复核方案能否达到目标，调整预算和时间表 | `reports/` 计划一节 |

阶段与闸门：

1. S0 环境：G0 = CPU / GPU 测试全过，主模型 MFU ≥ 30%，峰值显存 < 75 GB。
2. S1 数据第一遍（`PRESET=abl`）与分词器繁殖度审计，结束时冻结 `meta_abl.json`。
3. S2 tiny 消融（两卡先跑 P0、P1 共 10 组；2026-12-25 按用户要求由 16 组精简），G1 定下骨干、学习率和开关。
4. S3 数据第二遍（`PRESET=lean60`），与 S2 并行。
5. S4 阶段 1，24B token，用 `NGPU=2 bash scripts/launch_stage1.sh` 启动：先过数据闸门和 60 步短测，结束时给最后一个检查点打 KEEP。
6. S5 退火 6B token、检查点平均、导出 Qwen3.5、下游评测（与同算力基线同一套脚本）；结束后关机。

规则（2026-12-25 按用户要求加入）：

- G1：用 `python -m lm05b.tools.summarize_runs --prefix tiny_ --seeds tiny_a0_base_s1,tiny_a0_base_s2 --k 3 --floor 0.003` 出表。比较各组第 7630 步的平均验证 BPB 与两个种子均值之差；差值超过 max(3 × 最终种子差, 0.003) 才算更好或更差，其余算没有明显差别。单个领域的差只作旁证。只采纳不影响 Qwen3.5 导出的改动。
- 小模型评测以 BPB 和完形（cloze）口径为主：`scripts/eval_model.sh` 跑验证文本 BPB 和完形套件，并给出 DataDecide 的连续指标（按字符归一化的答案概率）与正确答案 BPB。MMLU 用 continuation 形式，字母选择题口径只作参考。
- 同算力基线：Pythia-410M 的 step14000（29.4B token，同 token 数）、step19000（39.8B，约同 6ND 算力）、step143000（最终），用 `scripts/eval_baseline_pythia.sh`，与 lm05b 同一套脚本。
- 阶段 1 闸门：每个数据源最多重复 2.5 轮（`lm05b.tools.check_data`）；主配置 60 步短测每 20 步做评测、诊断和检查点（`scripts/smoke_test.sh`，峰值显存 < 75 GB）。
- 续训：KEEP 检查点不会被清理，也保留 optim.pt。要加 token 时调大阶段 1 配置的 `train_tokens`，用同一 run_name 接着训稳定段，再从新末尾分支退火；数据要相应扩充。
- 评测环境 `envs/lm05b_eval` 与训练环境分开（经 .pth 复用训练 venv 的包），不在训练 venv 里装评测依赖。

文件：`status.json`（watchdog 每分钟更新）、`status_history.jsonl`、`decisions.md`（决策记录）、`reports/<时间>.md`（每次检查的综合报告，九个智能体各一节）。
