# Text-to-SQL 训练前后推理对比：统计脚本与汇总

对应文档：[agentic_rl_text2sql/docs/text2sql_训练前后推理对比.md](../../../agentic_rl_text2sql/docs/text2sql_训练前后推理对比.md)。

- `items_analysis.py`：从 `../data/items_cols.txt`、`../data/items_meta_{dev,test}.csv` 逐题重算整体数字、按基线结果分组的归因、逐题上升 / 下降、难度与按库切片；输出 `items_summary.json`。脚本开头的输入、输出路径是整理时的本地路径，使用前改成仓库里的相对路径。
- `machine_cmp.py`、`machine_read.py`：在训练实例上对 dev 的完整轨迹做行为统计和抽样查看（只用 CPU）。完整轨迹不随仓库发布。
