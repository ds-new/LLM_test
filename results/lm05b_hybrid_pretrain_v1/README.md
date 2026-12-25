# lm05b 的运行记录（第一阶段，2026-12-25）

[lm05b_hybrid_pretrain](../../lm05b_hybrid_pretrain/README.md) 在 AutoDL 2 × A800 上的一次运行。上传时处于 S1（第一遍数据），训练还没开始，所以这里只有环境、吞吐、分词器和数据准备的记录，没有 loss 曲线、检查点或评测结果。先看 [REPORT.md](REPORT.md)。

| 路径 | 内容 |
|---|---|
| [REPORT.md](REPORT.md) | 第一阶段报告：结论、吞吐优化的过程与内核分解、两卡基准、分词器审计、数据故障与修复、磁盘清理、计划复核、建议 |
| figures/ | 图 1 单卡吞吐优化（MFU 与内核分解），图 2 两种词表的分词效率 |
| tables/ | `single_gpu_profile.csv`（四个单卡配置，内核分组已更正）、`two_gpu_bench.csv`（五次两卡基准）、`tokenizer_vs_qwen3.csv` |
| agents/AGENTS.md | 九智能体章程：分工、阶段与闸门、自动动作 |
| agents/decisions.md | 决策记录（13:18 起，含用户同意的删除清单与每次改动的理由） |
| agents/reports/ | 每次定时检查的综合报告，九个智能体各一节：14:10、15:00 |
| agents/status.json、status_history.jsonl | watchdog 每分钟写的状态（GPU、磁盘、任务、日志尾部）及其历史 |
| agents/pipeline.sh、run_data.sh、data_resume.sh | 两次检查之间的常备指令：数据两遍、数据冻结后自动开消融、lane B 故障后的恢复 |
| agents/tokenizer_vs_qwen3.py | 与 Qwen3 词表在同一批文档上对比 bytes/token 的脚本 |
| tokenizer/ | `fertility.json`（训练时的审计）、`fertility_vs_qwen3.json`、`tokenizer_config.json`；`tokenizer.json`（5.2 MB）另附，见下 |
| logs/bench_main_2gpu*.log | 两卡吞吐基准：最初的 FlexAttention、G0、短卷积内核、micro 8、expandable_segments；`bench_main_2gpu.log` 是第一次两卡基准（未指定 micro-batch，bench 默认 8；FlexAttention），显存溢出 |
| logs/profile_main_*.log | 单卡逐内核剖析：Flex、SDPA、FA2、短卷积内核；`profile_main_mb8_fa2.log` 是短卷积换内核之前 micro 8 的显存溢出 |
| logs/pytest*.log | 实例上的 CPU / GPU 测试 |
| logs/data_main.log、prepare_lane_a.log、prepare_lane_b.log、data_resume.log | 数据下载、分词器训练与分词；lane B 的超时报错在 `prepare_lane_b.log` |
| logs/pipeline.log、watchdog.log | 常备指令与 watchdog 的启动记录 |

没有上传的：下载的原始数据、分词后的分片、模型和检查点（还没有）。wandb 记录从消融开始才有。

`tokenizer.json` 由上传命令里的可选一步从实例取回，放在 `tokenizer/tokenizer.json`；有了它，就能用同样的分词器复现数据分片。
