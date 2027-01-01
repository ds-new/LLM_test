# 协调侧的工作记录（2026-12-31 补传）

决策智能体（总控）在容器一侧留下的记录；实例上的记录在 `agents/` 的其他目录。下表每一行是一类。

机器标识已换成占位符：〈实例地址〉、〈容器名〉、〈标识〉、〈机器标识清单〉、〈xsrf〉。

| 路径 | 内容 |
| --- | --- |
| check_prompts/ | `next_check_HHMM.txt`：12-28 14:15 到 12-30 16:50 各次定时检查发出的提示原文，共 14 份。收的是发出的那一版；更早的检查没有存提示。文件名是那次检查的开始时间，结果见 `agents/reports/` 里同一时间的报告。`reminder_HHMM.txt` 是 12-31 的 6 条短提醒。 |
| redteam_briefs/ | `rt_brief_HHMM.md`：保存下来的 15 份交给红队子智能体的审查材料（12-29 02:35 起），红队的结论在 `agents/redteam/`。<br>`ana_brief_0835.md`、`ana_brief_1245.md`：交给分析的材料。<br>`rt0600_inputs.md`、`rt1010_inputs.md`：12-28 两次审查的输入。<br>`rt_clause_*`：12-30 写进报告和决定记录的红队复核结论段，中英各一份。<br>`rt1415/`：12-28 14:15 交给红队的检查任务、报告草稿和决定草稿。 |
| check_outputs/ | 检查时读回的原始输出：<br>`rt1415/`：12-28 14:15 检查各个脚本的日志。<br>`exports/`：保存下来的 11 份训练指标摘录，取自 10 次检查，每 10 步一条，字段为步、loss、梯度范数、学习率比例、token（十亿）、裁剪阈值。<br>`analysis/`：12-30 对第 24000、25000 步检查点的分析。<br>`instance_copies/`：检查时取回容器的 3 个实例文件，sha256 前 16 位与包里报告和红队记录中记下的一致。<br>`abl_rows_*.txt`、`abl1820.csv`：第 0 层消融的结果行。<br>`expected_1900.txt`、`expected_a2*.sha16`：派生检查脚本的期望哈希。<br>`watch_test_1125.log`：`watch_switch_1231.py` 的容器测试。 |
| proposals/ | `proposal_c_code_1245_v2.md`：口径 (c) 里代码那一半的对照方案（12-30 12:45 草案第 2 版），后来并入 12-31 采纳的提案 v3。 |
| report_history/ | `REPORT_before_MMDD_HHMM.md`、`README_before_MMDD_HHMM.md`：报告和 `results/lm05b_hybrid_pretrain_v1/README.md` 在修改之前保存下来的全文，12-28 18:20 到 12-31 19:00，共 23 份（报告 16 份、README 7 份）。12-30 08:35、12:45 和 12-31 07:20 三次修改前的版本没有留底，那三次改了什么见 `report_edits/` 里的脚本。 |
| report_edits/ | 改报告、决定记录和检查提示用的 19 个脚本（`upd_report_*`、`fix_report_0835.py`、`rt_fix_report_1450.py`、`edit_*`、`mk_reminder_1045.py`）。文件名里的时间是所属检查的时间。 |
| superseded_scripts/ | 被替换的脚本版本，实际运行的版本在 `agents/` 各目录：<br>`cloze_0830/`：完形评测的 08:30 初版，审查后改成 `cloze_0900/`。<br>`c3_1230_v1/`、`c3sub_1310/`：提案 v3 脚本的初版。<br>`derive_a24000_v1/`、`l03x_a25000_v1/`：检查链的初版。<br>`modelscope_1605_v1/`：上传脚本和模型卡的初版。 |
| tests/ | `test_osr_indep.py`：在容器里把 `agents/check_1600_osr_sanity.py` 的独立前向与 open-sci-ref 自带的建模代码对比（MHA 与 GQA，含反例）。 |
| tools/ | `export_report_pdf.py`：把 `REPORT.md` 连同图导出成 `reports/06_lm05b_0.5B混合结构从零预训练_实验报告.pdf`。<br>`fix_docx.py`、`formula_images.py`：12-28 生成训练方案 Word 文档和 PDF 的后处理。<br>`mk_ablate6.py`：从 `check_0200_ablate5.py` 生成单头变体的 `check_0600_ablate6.py`。 |

没有收的：
- 草稿；
- 分段上传用的副本（base64、JS 包装、JSON 包装、压缩包）；
- 仓库里已有同内容的文件，包括 `decisions.md` 的历次旧副本，它们都是现在这份的前缀；
- Python 缓存；
- 12-31 19:00 的上传包本身；
- open-sci-ref 的建模与配置代码（第三方代码）；
- 打包时用的扫描脚本和整理脚本（它们按设计含有机器标识）。
