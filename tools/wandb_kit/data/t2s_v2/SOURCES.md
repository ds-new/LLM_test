# data/t2s_v2 的来源

- `train_curves_compact.csv`、`train_eval.csv`：Agentic RL v2 报告附带的两张表，原样复制（md5 f1957d7f…、72801e8b…）。训练机上还有更全的 `train_curves_full.csv` 与 TensorBoard 事件，没有收进来；机器开机后可用 `backfill.py --t2s-v2-full / --t2s-v2-tb` 补到同一个 run。
- `posteval_models.csv`、`posteval_compare.csv`：从 v2 报告第 3 节和项目记录里抄的事后评测数字（每行写了出处）；不是从逐题记录重算的。
