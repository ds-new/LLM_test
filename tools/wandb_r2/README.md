# wandb_r2：路线 ② 的全部训练上 wandb

**怎么用（Mac）**：双击 `上传到wandb.command`，或在终端里运行 `bash ~/LLM_test/tools/wandb_r2/r2_wandb.sh`。

它依次做：

1. 检查 `~/.venvs/wandb` 和 wandb 包；检查是否已登录。没登录就调用 `wandb login`，**由你自己粘贴密钥**（脚本不接收、不保存、不打印密钥）。
2. 把已经结束的训练整条上传：仓库里 `agentic_rl_route2_finqa_open/results/runs/` 的 27 条，加上导出之后才结束的 6 条（从训练机取一次，需要训练机开着）。
3. 上传评测汇总：一张总表加若干柱状图（run `r2-eval-summary`）。
4. 给还在跑和排队中的训练开实时转发（第四轮 4 条、ScienceWorld 3 条）；还没开始的会等文件出现。

可以放心重复运行：每条训练的 run id 固定，传过的步不会重传。训练机没开时先传仓库里已有的，之后再运行一次补齐。

**去哪里看**：脚本结束时会打印两个项目的网页地址（FinQA-Open：`finrl-r2`；ScienceWorld：`agentic-rl-sw`）。在项目页按 Group 分组：

| Group | 内容 |
|---|---|
| 01-pure-rl | 纯 RL：三种信用分配 × 两个种子，以及续训 |
| 02-sft | 各版 SFT |
| 03-sft-rl | SFT 之后接 RL（含最好的模型与最终模型） |
| 04-off-policy | 采样落后 10 步：不修正 / 比值修正 |
| 05-round4-robust | 第四轮：稳健版大 SFT、对照大 SFT、两条 RL |
| smoke / discarded | 试跑、作废的运行 |
| evals | 评测汇总表与柱状图 |

每条曲线里：`train/`（loss、ppo_kl、裁剪比例、梯度）、`rollout/`（采样时的正确率、调用数等）、`eval/`（训练中评测）、`credit/`（信用分配诊断）、`perf/`（速度）。

其他命令：`bash tools/wandb_r2/r2_wandb.sh status`（进度）、`… stop`（停实时转发；训练机关机后记得停）。

说明：
- 训练机地址不放在仓库里，读 `~/.wandb_kit/r2_host`（一行：`主机 端口`）。
- 清单在 `runs.txt`，新增训练时加一行即可。
- 12-04 那六条当时因为没登录只写了离线目录；本脚本整条在线重传后，把旧离线目录改名为 `~/.wandb_kit/sidecar_offline.superseded` 留档，不要再对它 `wandb sync`。
- 第一次 MMLU 评测已作废，不进汇总表；重测结果随下一次导出进表。
- 更早的项目（R1-Zero、Text-to-SQL v1 / v2）用 `python tools/wandb_kit/backfill.py`，见 `tools/wandb_kit/README.md`。
