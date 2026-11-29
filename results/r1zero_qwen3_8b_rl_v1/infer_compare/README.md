# R1-Zero 训练前后推理对比：统计脚本与汇总

对应文档：[r1zero_qwen3_8b_rl/docs/r1zero_训练前后推理对比.md](../../../r1zero_qwen3_8b_rl/docs/r1zero_训练前后推理对比.md)。

- `extract.py`、`extra.py`、`loop.py`、`probe.py`、`patch1.py`、`show.py`：在训练实例上对完整评测的逐条生成做逐条特征抽取、判分和抽样查看（只用 CPU）。脚本里的路径是实例上的路径。
- `agg.py`、`boot_groups.py`：汇总与按题配对 bootstrap。
- `remote_out/`：从实例取回的汇总结果（整体数字、分组、行为统计、候选例子的每题计数）。不含逐条生成原文。

逐条生成、模型权重和数据集不随仓库发布。基座（step 0）和 step 25 的逐条生成在整理时已不在盘上。
