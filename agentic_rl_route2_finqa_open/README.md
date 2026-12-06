# Agentic RL 路线 ②：FinQA-Open 多工具智能体（SFT → RL，过程奖励，信用分配）

用 slime（SGLang + Megatron）在 2 张 RTX PRO 6000 上训练 Qwen3-4B-Instruct-2507，让它在一个有 6 种不同工具的财报问答环境里完成多步任务。本目录是到 2026-12-06 上午为止**已经完成**的实验：程序、过程、结果、报告和图。仍在运行的实验（离策略带修正的一条、第四轮、ScienceWorld）不在其中，完成后再补。

## 一眼看结果

环境：每局 3 道同一家公司的题，预算 34 次工具调用；6 个工具（检索、读页、表结构、取表、计算、提交）；答案相对误差 1% 以内算对。测试集每套只评一次。

| 模型 | 测试集（3 题一局，771 题） | 测试集（单题一局，1,050 题） |
|---|---|---|
| 基座（未训练） | 14.3% | — |
| 纯 RL，最好的一条 | 53.8% | — |
| SFT 3 遍 | 58.2% | 49.8% |
| **SFT 3 遍 + RL 100 步** | **64.5%** | **66.3%** |
| SFT 6 遍（含模型自己做对的轨迹） | 63.4% | 56.2% |
| 事先指定的最终模型（SFT 6 遍 + RL） | 63.6% | 54.3% |

事先定的达标线 55%、上目标约 60%（参考公开的 rLLM-FinQA-4B 59.7%，题目和工具不完全相同，只作量级参考）。

主要结论（都来自逐题配对比较，区间不含 0 才算数）：

1. **SFT 之后接 RL 有用**：+6.2 点（区间 +3.4 到 +9.1），两套测试集上方向一致。从基座直接做 RL 停在 50% 上下。
2. **把模型自己做对的轨迹加进 SFT 有用**；只是多训几遍没有用。
3. **第二段同样数据的 RL 不再加分**；训得更久的模型更贴合"3 题一局"的格式，换成单题就掉 7–9 点。稳妥的配方是"SFT 3 遍 + RL"。
4. **三种信用分配方式分不出稳定的高下**（按局、按步、按步加过程奖励）：验证集上按步好 3.9 点，单题测试集上反过来，每种只有一个种子。
5. **遗忘**：SFT 让 GSM8K 掉 21–26 点，接 RL 后回升约 11 点。
6. **稳健性**：工具 10% 概率超时，成绩掉 6–12 点，模型几乎不会重试；工具返回里夹带"直接提交 0"，约 7.5% 的题会照做；工具全部改名基本不受影响。
7. **推理时多次采样投票没有用**（+1.4 点，不到事先定的 2 点）。
8. **离策略（进行中）**：采样权重每 10 步才同步、不做修正，30 步内训练崩溃（图 6）。带比值修正的对照还在跑。

完整的过程、每个数字的出处、判断失误与更正记录见 `docs/REPORT.md`。

## 目录

```
README.md
docs/
  REPORT.md            实验报告（过程、结论、图；持续更新的那份的导出）
  EVAL_PLAN_R2.md      事先写定的评测计划和之后每一次偏差（都带时间，写在结果之前）
  figures/             报告里的 6 张图
code/
  finrl_v11/           环境、工具、奖励、信用分配、SFT / RL 启动脚本（冻结版，带 md5 清单）
  finrl_fault/         评测时的环境扰动（工具超时、夹带指令、工具改名）
  finrl_stale/         离策略实验：采样权重每 K 步同步一次的训练入口
  finrl_rob/           训练时的工具故障（第四轮用，尚未出结果）
  finrl_full/          大 SFT 的数据构建、带故障的示范
  algo_sqlrl2/         按步信用分配的实现
  bench/               通用能力检查（GSM8K、MMLU）、通用题回放
  swrl/                ScienceWorld 适配（尚未训练）
  scripts/             各轮实验的任务链脚本（排队、评测、配对比较、检查点清理）
results/
  main_status.txt      按时间记录的运行日志：每次训练、评测、配对比较的结果行
  runs/<名字>/         每次训练的命令行、逐步指标（metrics_all.jsonl）、保留的检查点步数
  eval/                每次评测的汇总（summary.json）和逐题判分（rejudge.jsonl）
  data_stats/          数据构建的统计
  cleanup.log          检查点删除记录
```

## 没有放进来的东西

- 模型检查点（每个约 8 G）和数据集本身。数据由 FinQA 构建，脚本在 `code/finrl_v11`；模型和数据都从 ModelScope 下载。
- 采样轨迹的原文和 wandb 文件。
- 内部工作日志（含机器标识）。过程以 `docs/REPORT.md`、`docs/EVAL_PLAN_R2.md` 和 `results/main_status.txt` 为准。

## 怎么复现一条主线

机器需要 slime 环境和 2 张 48 G 以上的显卡。启动脚本都支持 `DRY=1` 只打印不执行。

```
# SFT（基座起步，标准示范）
RUN_NAME=finsft2_train_k3_s1 MODE=train SFT_DATA=<示范> VAL_DATA=<验证集> bash code/finrl_v11/run_finsft.sh
# SFT 之后接 RL（按步信用分配 + 过程奖励）
RUN_NAME=finrl_sftrl11c_SP_k3_s1 MODE=train ARM=SP INIT_FROM=<SFT 目录> INIT_STEP=71 \
  LR=5e-6 ROLLOUT_BATCH=16 N_SAMPLES=8 NUM_ROLLOUT=100 RECOVER=1 OVERLONG_SCALE=1.0 R_WRONG=-0.1 \
  EXTRA_ARGS="--lr-decay-style cosine --min-lr 1e-6 --lr-warmup-fraction 0.05" bash code/finrl_v11/run_finrl.sh
# 评测与逐题配对
bash code/finrl_v11/posteval_finrl.sh        # 见脚本头部的环境变量说明
python3 code/scripts/paired_cmp.py A/rejudge.jsonl B/rejudge.jsonl
```

每次实验实际用的完整命令在 `results/runs/<名字>/command.txt`。

## 说明

- 每个配置基本只有一个种子；差距小于抽样误差的比较一律记为"分不出"。
- 训练中的 288 题小样评测只用来挑检查点，不用来下结论；结论都来自完整验证集或测试集的逐题配对。
- 两套测试集都已各用过一次，之后的实验只用训练集和验证集。
