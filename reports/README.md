# 实验报告汇总

各个实验项目写成的完整报告（过程、结论、图表），按时间排列。PDF 是报告的原样导出，图表都在里面，可以直接在 GitHub 上打开看。

| # | 报告 | 写于 | 内容 | 对应的代码与结果 |
|---|---|---|---|---|
| 01 | [r1zero：Qwen3-8B-Base R1-Zero 训练总结](01_r1zero_Qwen3-8B_R1-Zero训练总结.pdf) | 2026-11-18 起，11-22 收尾 | 从基座模型直接做 RL（R1-Zero 路线）的三轮训练、蒸馏 SFT、SFT 后再 RL，以及最终结论 | `r1zero_qwen3_8b_rl/`、`results/r1zero_qwen3_8b_rl_v1/` |
| 02 | [A800 预训练：已完成实验的过程、结论与图表](02_A800预训练_已完成实验的过程结论与图表.pdf) | 2026-11-24 | 约 0.5B 模型从头预训练的 12 批实验：学习率与种子噪声、分词器对照、数据工程、μP、scaling law、调度、优化器、17 组结构消融、机理分析 | `decoder_from_scratch/`、`results/a800/` |
| 03 | [Agentic RL：多轮 Text-to-SQL 三组奖励对照](03_AgenticRL_Text-to-SQL三组奖励对照_实验总结.pdf) | 2026-11-27 | slime 上的多轮工具调用 RL，比较只看结果、密集过程奖励、逐轮进步量三种奖励；归因分析；slime 与 verl 对比 | `agentic_rl_text2sql/`、`results/agentic_rl_text2sql_v1/` |
| 04 | [Agentic RL v2：隐藏表结构 + 6 个工具 + 调用成本](04_AgenticRL_v2_改造版Text-to-SQL/AGENTIC_RL_V2_报告.md) | 2026-11-30 | 改造后的 Text-to-SQL：表结构要靠工具去查，每次调用记成本，两臂各两个种子；含评测计划、图和画图脚本 | 本目录 `04_AgenticRL_v2_改造版Text-to-SQL/` |
| 05 | [Agentic RL 路线 ②：FinQA-Open 多工具智能体](05_AgenticRL_路线2_FinQA-Open多工具智能体_实验报告.pdf) | 2026-12-05 起，12-09 收尾（本份导出于 12-09 21:02） | 6 种不同工具的财报问答环境；纯 RL、SFT、SFT 后接 RL 的比较；三种信用分配；两套测试集；遗忘、稳健性、离策略等专题；大 SFT 与留出题 RL；长程任务 ScienceWorld 的五到八轮、虚假失败与中途分支实验、收尾总结 | `agentic_rl_route2_finqa_open/` |
| 06 | [lm05b：0.5B 混合结构从零预训练——实验报告](06_lm05b_0.5B混合结构从零预训练_实验报告.pdf) | 2026-12-25 起，2027-01-02 收尾（本份导出于 01-02 19:17） | 2 × A800 上从零预训练 0.5B 混合结构（Gated DeltaNet 与门控注意力 3 : 1），共 300 亿 token：吞吐闸门（单卡 MFU 13% → 41%，两卡 38%）、64K 分词器审计、数据管线故障与修复、tiny 消融与闸门 G1、阶段 1（240 亿 token）、第 0 层衰减失控与补丁、退火（60 亿 token）、最终评测（英文完形与同 token 的 DataDecide-300M 持平但不稳健；201 篇英文与中文、代码、数学的 BPB 对照）、方案表 5 项消融、计划复核与建议，01-01 补做的 transformer loop（循环深度）消融与实际生成测试，01-02 的线性注意力（GDN-2、KDA）与 MoE 的 tiny 对比 | `lm05b_hybrid_pretrain/`、`results/lm05b_hybrid_pretrain_v1/` |

说明：

- 第 05 份已收尾。它的 Markdown 版在 `agentic_rl_route2_finqa_open/docs/REPORT.md`，过程中的提问与决定在同目录的 `QUESTIONS.md`。
- 第 06 份已收尾。它的 Markdown 版在 `results/lm05b_hybrid_pretrain_v1/REPORT.md`；每项决定在同目录的 `agents/decisions.md`，每次检查的报告在 `agents/reports/`，红队审查在 `agents/redteam/`；训练方案原文见 `lm05b_hybrid_pretrain/docs/训练方案.pdf`。
- 另有三份"训练前后推理效果对比"在各项目的 `docs/` 下，汇总在 `results/RL_训练前后推理对比_汇总.md`。
- 报告里的机器标识已去掉。
