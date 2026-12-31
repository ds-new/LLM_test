# wandb_kit：在 wandb 上看训练过程

两件事：

1. **回填**（`backfill.py`）：把已经跑完、当时没开 wandb 的训练（R1-Zero 各轮、Text-to-SQL v1 三组、v2 四组）按训练步写成 wandb run，看得到完整的过程曲线。
2. **旁路同步**（`sidecar.py`）：今后的训练一边跑、一边把落盘的指标推到 wandb，能看实时曲线。与框架无关，不改训练命令，训练中途启动也行。

> **还没在真的 wandb 上跑过。** 写这套工具的云端环境没有 wandb 包、也连不上 wandb，所以只验证了 dry-run（不需要 wandb 包）和单元测试（用假的 wandb 模块）。第一次真上传请先用 `--project-prefix test-` 试一遍（见下文），确认没问题再正式传。没验证过的地方都列在最后一节。

密钥只由你自己输入（`wandb login`）。这些脚本不接收、不保存、不打印密钥：登录检查只看"有没有"登录信息；从启动脚本读 config 时，名字里带 key / token / secret / password 的参数一律记成 `<已隐藏>`。

---

## 一、第一次：把已完成的训练回填上去（在 Mac 上）

```bash
cd ~/LLM_test
pip install wandb                       # 本工具只依赖 wandb 和 Python 3.9+ 标准库
wandb login                             # 按提示粘贴你自己的密钥（https://wandb.ai/authorize）
python tools/wandb_kit/backfill.py --check      # 预检：是否已登录、能否连通（不显示密钥）
python tools/wandb_kit/backfill.py --dry-run    # 看一眼将创建哪些 run、每个 run 的指标和步数、前后各 2 行
python tools/wandb_kit/backfill.py --project-prefix test-   # 建议：先传到 test- 开头的项目里试
python tools/wandb_kit/backfill.py              # 正式上传
```

- 只传一部分：`--only r1zero`、`--only t2s_v1`、`--only t2s_v2`；只传某几个 run：`--run r1z-r3d --run t2s-v1-a`。
- 想放到团队空间：`--entity <团队名>`；默认是登录用户自己的默认 entity。
- 试完不要了：在 wandb 网页上删掉 `test-` 开头的两个项目即可。

**可以放心重复运行。** 每个 run 的 id 是固定的（如 `r1z-r3d`、`t2s-v1-a`），用 `resume="allow"` 续写同一个 run；已经记过的步不会再记（看服务器上这个 run 的进度），数据没变的 run 直接跳过。

**跑完去哪里看**：`https://wandb.ai/<你的用户名>/r1zero-qwen3-8b` 和 `https://wandb.ai/<你的用户名>/agentic-rl-text2sql`。

- 在项目页左侧的 run 列表里按 **Group** 分组：R1-Zero 分 `mainline`（主线 round1 → round3-D）、`sft-rl`（E、F）、`discarded`（崩溃 / 回滚前作废的段落）、`smoke`、`summary`（汇总表）；Text-to-SQL 分 `v1`、`v2`。
- 主线的几个 run 首尾相接（横轴是全局训练步），同时勾选 round1 … round3-D 就是一条按阶段着色的完整曲线。
- 汇总表在 `r1z-full-evals`（全部完整评测）、`r1z-pipeline-events`（流水线事件与决策日志）、`t2s-v1-posteval`、`t2s-v2-posteval` 这几个 run 的 Tables 里。
- 每个 run 的 Overview 里有说明（notes）、config（文档里能确定的超参）和 summary（阶段结论、最终评测、所选检查点）。

### 连不上 wandb 时回填

```bash
python tools/wandb_kit/backfill.py --offline          # 写到 ~/.wandb_kit/offline，不需要网络、不需要登录
wandb sync ~/.wandb_kit/offline/wandb/offline-run-*   # 之后在能上网的电脑上补传
```
离线导出每个 run 只导出一次（本地记录在 `~/.wandb_kit/backfill_state.json`），每个离线目录只 `wandb sync` 一次。

### 会建哪些 run（dry-run 的结果）

**r1zero-qwen3-8b（16 个 run，229 个有数据的步）**

| run id | group | 步 | 内容 |
|---|---|---|---|
| r1z-r1 | mainline | 0–49（50 步） | 第一轮（11/06 起）；第 0、25 步是完整验证集（旧判分） |
| r1z-r2 | mainline | 40–76（37 步） | 第二轮最终轨迹；评选集分数；第 46、76 步完整评测 |
| r1z-r3a / r3b / r3c / r3d | mainline | 77–96 / 97–116 / 117–136 / 137–156 | 第三轮 A（每批更新 8 次）、B（动态采样）、C（lr 2e-6）、D（边界题）；各阶段的完整评测与阶段结论 |
| r1z-f-stage1 | sft-rl | 1–20 | 在 SFT 模型上做 RL（两份日志拼成一条）；第 20 步完整评测 |
| r1z-e-sft | sft-rl | 无曲线 | 蒸馏 SFT 的完整评测汇总（仓库里没有逐步 loss） |
| r1z-r1-try1 | discarded | 0–19 | 第一轮第一次启动，第 19 步崩溃 |
| r1z-badrun | discarded | 41–47 | 第二轮被重置回基座的几步 |
| r1z-rollback-1116a / 1116b / 1117 | discarded | 47–56 / 49 / 77 | 回滚前作废的段落 |
| r1z-smoke | smoke | 1–3 | 冒烟测试 |
| r1z-full-evals | summary | 表格 | 13 行：基座、step 25、46 … 156、E、F 的完整评测 |
| r1z-pipeline-events | summary | 表格 | 755 条流水线事件 + E/F 阶段日志 |

**agentic-rl-text2sql（9 个 run，657 个有数据的步）**

| run id | group | 步 | 内容 |
|---|---|---|---|
| t2s-v1-a / b / c | v1 | 0–150（151 步） | 三组奖励（A 结果奖励、B 加过程奖励、C 势函数差分）；训练采样、trace 统计、优化、耗时、训练中评测、事后评测 |
| t2s-v1-posteval | v1 | 表格 | 事后评测主表、配对比较 |
| t2s-v2-cost-s1 / cost-s2 / nocost-s1 / nocost-s2 | v2 | 0–50（51 步） | 两臂 × 两种子；训练采样（5 列精简表）、训练中评测、事后评测 |
| t2s-v2-posteval | v2 | 表格 | 各模型准确率与调用数、主比较 |

### 步（横轴）的含义

- **R1-Zero**：verl 原生的 global_step（和 verl 开 wandb 时一样）。第 s 步的训练指标属于第 s 次参数更新；第 s 步的验证在第 s 次更新之后。
- **Text-to-SQL**：已完成的参数更新次数 k（与 v1 报告的横轴一致）。第 k 步的训练指标是更新 k 次后的策略采的样；第 k 步的评测是更新 k 次之后的模型。v1 的原始表第 s 行记在 k = s−1；v1 的 `eval j` 记在 k = j+1（`eval 0` 为训练前，k = 0）。

每一行另外带一个 `train_step` 键，所有图默认以它为横轴（这样以后补充的数据也能对齐，见第四节）。

### 指标名 ↔ 含义 ↔ 来源

**R1-Zero**（来源：`results/r1zero_qwen3_8b_rl_v1/metrics/*.jsonl`）：verl 的指标**原名照搬**，和以后 verl 打开 wandb 时的名字一致。常看的几个：

| 指标 | 含义 | 来源 |
|---|---|---|
| `critic/score/mean` | 每条回答的平均得分（含超长惩罚） | verl 原始字段 |
| `response_length/mean`、`response_length/clip_ratio` | 平均回答长度、写到上限的比例（截断率） | 同上 |
| `actor/entropy`、`actor/grad_norm`、`actor/pg_clipfrac`、`actor/ppo_kl`、`actor/lr` | 熵、梯度范数、裁剪比例、新旧策略 KL、学习率 | 同上 |
| `timing_s/step`、`timing_s/gen`、`timing_s/update_actor`、`perf/mfu/actor`、`perf/max_memory_allocated_gb` | 每步耗时与各环节耗时、MFU、显存 | 同上 |
| `rollout_corr/*` | 生成端与训练端的概率差异（第三轮 C 起才有） | 同上 |
| `train/num_gen_batches` | 动态采样每步生成的批数（F 阶段） | 同上 |
| `val-core/<集>/acc/mean@1` | 训练中验证的正确率：第一轮是完整验证集，第二轮起是 400 条评选集，F 是 F 的评选集 | 同上 |
| `val-core/select400_weighted_acc` | **派生**：评选集的按样本数加权分（MATH-500 200 + AMC23 80 + AIME24 60 + AIME25 60），即报告里的"评选分" | 由上一行按权重算 |
| `full_eval/<集>/acc`（集 = math500、amc23、aime24、aime25、aime26） | 完整评测（MATH-500 全量；AMC23、AIME 每题 16 次）；记在被评测的那一步 | `metrics_final_eval_*.jsonl`（v2 判分）；round1 的 0、25 步来自主文件（旧判分）；F 第 20 步来自 `F/summary.json` |
| `full_eval/avg4_acc` | **派生**：四个原评测集等权平均（报告里的"四集平均"） | 由上一行算 |
| `full_eval/<集>/complete_rate`、`repeat_rate`、`mean_tokens` | 写完的比例、重复比例、平均 token（只有 E、F） | `E/summary.json`、`F/summary.json` |
| summary：`stage_result/*` | 阶段结论（配对 bootstrap，四集平均差与 95% 区间，百分点） | `audit/stage_*_result.json`；A 来自 README |

**Text-to-SQL v1**（来源：`results/agentic_rl_text2sql_v1/data/`）

| 指标 | 含义 | 来源（文件 · 列） |
|---|---|---|
| `train/acc`、`train/submitted` | 本步采样轨迹的答对率、提交率 | `steps_<组>.csv` · acc、submitted |
| `train/score`、`train/outcome`、`train/phi_final` | 平均奖励、结果奖励、最终势函数 Φ | · score、outcome、phi_final |
| `train/n_turns`、`train/turns_frac_1…6` | 平均轮数、各轮数的轨迹占比（空值没写，不当 0） | · n_turns、turns_frac_* |
| `train/exec_ok_rate`、`train/n_tool_errors`、`train/truncated`、`train/segments` | 执行成功率、工具报错数、截断率、训练片段数 | · 同名列 |
| `trace/*`（acc_given_sub、exec_mean、exec_sub_mean、const_rate、invalid_rate、text_final、direct_submit、ntok_mean、score_* …） | 从逐条轨迹统计：提交后答对率、平均执行次数、常量提交率、格式错误率、纯文本收尾率、不试跑直接提交率、平均 token、各类轨迹的平均奖励 | · tr_* 列 |
| `optim/loss`、`optim/entropy`、`optim/grad_norm` | 损失、熵、梯度范数 | · loss、entropy、grad_norm |
| `perf/step_time`、`perf/train_time`、`perf/rollout_time`、`perf/wall_s` | 每步、训练、采样耗时（秒），日志时间差 | · step_time、train_time、rollout_time、wall_s |
| `perf/train_tokens`、`perf/loss_tokens`、`perf/gpu0_peak_gb`、`perf/gpu1_peak_gb` | 训练 token、计入损失的 token、显存峰值 | · 同名列 |
| `eval/val`、`eval/dev`、`eval/*_resp_len`、`eval/*_trunc` | 训练中贪心评测（在线判分）：val 696 题、dev 1,034 题的正确率、回答长度、截断率 | `eval_<组>.csv` |
| `posteval/val_acc`、`dev_acc`、`test_acc` | 事后评测（严格判法 + 串行重判），记在检查点的 k = iter+1；第 0 步是基线 | `final_acc.csv`（subset=all，metric=correct_strict_rescored） |
| summary：`select/*`、`final/*` | 所选检查点、它的事后评测与区间 | `select_<组>.json`、`final_acc.csv` |

**Text-to-SQL v2**（来源：`tools/wandb_kit/data/t2s_v2/`，见其中 SOURCES.md）

| 指标 | 含义 | 来源（文件 · 列） |
|---|---|---|
| `train/acc`、`train/submitted` | 本步采样的会话答对率、提交率 | `train_curves_compact.csv` · acc_permille、submitted_permille（÷1000） |
| `train/n_calls`、`train/gen_tokens` | 每局工具调用数、每局生成 token | · n_calls、gen_tokens |
| `perf/step_time` | 每步耗时（秒） | · step_time_s |
| `eval/val_sess`、`eval/val300` | 训练中贪心评测：100 个会话（3 题一组）、300 道单题 | `train_eval.csv` |
| `posteval/<集>_acc`（dev_sess3、dev_single、test_sess3、test_single） | 事后评测；第 0 步是训练前基线，第 50 步是所选点 | `posteval_models.csv`（从报告抄录，每行注明出处） |
| `full/*`、`tb/*` | 机器开机后补充的全量逐步表、TensorBoard 标量（见第四节） | `train_curves_full.csv`、`ckpt/<run>/tb` |

---

## 二、今后每台训练机：一次性设置

```bash
pip install wandb
wandb login                 # 你自己在终端里粘贴密钥；写进这台机器的 ~/.netrc
python tools/wandb_kit/sidecar.py --check    # 显示：是否已登录、api.wandb.ai 的 HTTP 状态、账号名（不显示密钥）
```

不要把密钥写进启动脚本、命令行参数或环境变量文件。尤其**不要用 slime 的 `--wandb-key`**：slime 会把全部命令行参数（`args.__dict__`）原样写进 wandb 的 config，密钥会出现在网页上（读 slime 79aa41a8 源码 `slime/observability/wandb_utils.py` 得出）。

## 三、训练启动时怎么开 wandb（三种方式）

### 推荐：旁路同步器（两个框架通用）

训练照常写本地指标文件，另起一个进程跟读并推送：

```bash
# verl：训练命令保留 trainer.logger=[console,file]，并设 VERL_FILE_LOGGER_PATH（R1-Zero 的 F 阶段就是这么写的）
VERL_FILE_LOGGER_PATH=$RUN/metrics.jsonl  python -m verl.trainer.main_ppo ... trainer.logger=[console,file]
nohup python tools/wandb_kit/sidecar.py --project r1zero-qwen3-8b --run-id r1z-g-stage1 --group g \
      --jsonl "$RUN/metrics.jsonl" --config-cmd $RUN/command.sh > $RUN/sidecar.log 2>&1 &

# slime：保留 --use-tensorboard（现在的脚本已有），跟读 TensorBoard 目录（含 slime 自己的全部指标和 sqlrl2/*）
nohup python tools/wandb_kit/sidecar.py --project agentic-rl-text2sql --run-id t2s-v3-cost-s1 --group v3 \
      --tb "$OUT_DIR/tb" --config-cmd run_sql_rl2.sh > $OUT_DIR/sidecar.log 2>&1 &
#   或者跟读 slime 的训练日志（解析 "perf N: {...}"、"sqlrl2 rollout N: {...}"、"eval N: {...}" 行）：
#   --slime-log "$OUT_DIR/train.attempt*.log"
```

为什么推荐它：
- **同一个 run 贯穿重启**：run id 由你指定且固定，进度记在 `~/.wandb_kit/sidecar/<run-id>.json`。训练崩溃重启、续训、sidecar 自己重启，都接着写同一个 run。verl 原生方式每次重启都会新开一个 run。
- **wandb 出问题不影响训练**：推送在训练进程之外，wandb 卡住或报错不会拖垮训练。
- **连不上自动转离线**：`--mode auto`（默认）能连就在线，连不上（或没登录）就写 `~/.wandb_kit/sidecar_offline/<run-id>/`，日志里会打印补传命令。
- **密钥不进 config**：`--config-cmd` 读启动脚本时会给像密钥的参数打码。
- 训练中途才想起来也可以启动：它会从文件开头补推已有的步。

几个参数：
- `--interval 30`：每 30 秒读一次。最新的一步要等更新的一步出现才推（同一步的指标可能分几行写），或空闲超过 `--hold-secs`（默认 600 秒）才推，所以网页上通常比训练慢一步。
- `--on-rewind skip|newrun`：训练回滚到更早的检查点重跑时（verl 的 file logger 重启会重写文件），`skip`（默认）丢弃已推过的步号，`newrun` 把之后的数据写到 `<run-id>-seg1`、`-seg2` …
- `--exit-after-idle 60`：60 分钟没有新数据就自己退出；`--once`：读一遍推完就退出。
- `--dry-run`：只解析一遍、打印将推送的步数和指标名，不连 wandb。

### 备选 A：slime 原生参数

slime（79aa41a8）自带 wandb 支持，参数在 `slime/utils/arguments.py` 第 1293–1362 行：

| 参数 | 作用 |
|---|---|
| `--use-wandb` | 打开 wandb |
| `--wandb-project <名>`、`--wandb-team <entity>`、`--wandb-group <组>` | 项目、entity、组；组名默认会加 6 位随机后缀，run 名为 `<组>_<后缀>-RANK_<rank>` |
| `--disable-wandb-random-suffix` | 不加随机后缀，run 名就是组名 |
| `--wandb-mode online|offline|disabled`、`--wandb-dir <目录>` | 模式（覆盖 `WANDB_MODE` 环境变量）、本地目录 |
| `--wandb-always-use-train-step` | 横轴都用训练步（默认 rollout/* 用 rollout 步） |
| `--log-multi-turn`、`--log-passrate`、`--log-reward-category <键>`、`--log-correct-samples` | 额外记录多轮信息、pass@n、奖励失败原因分类 |
| `--wandb-key`、`--wandb-host` | **不要用 `--wandb-key`**（会进 config，见上） |

它会记录：`rollout/*`（奖励、长度、截断等，横轴 `rollout/step`）、`train/*`（loss、grad_norm、学习率、每次参数更新一行，横轴 `train/step`）、`eval/*`（横轴 `eval/step`）、`perf/*`（各环节耗时、TFLOPS、`perf/step_time`）、`multi_turn/*`、`passrate/*`；我们的 `--custom-rollout-log-function-path rewards.rollout_log` 写的 `sqlrl2/*` 也会一起进 wandb（它没有专门的横轴定义，在网页上把 x 轴选成 `rollout/step` 即可）。

改法（`work/sqlrl2/run_sql_rl2.sh` 第 203、220 行附近）：

```bash
LOG_ARGS=(--use-tensorboard --tb-project-name "$OUT_DIR/tb" --tb-experiment-name "$RUN_NAME"
          --use-wandb --wandb-project agentic-rl-text2sql --wandb-group "$RUN_NAME" --disable-wandb-random-suffix)
export ... WANDB_MODE=online        # 原来是 WANDB_MODE=disabled；连不上 wandb 的机器改成 offline
```

限制：slime 在 `wandb.init` 里不指定 run id（`--wandb-run-id` 会被新生成的 id 覆盖），**每次重启都会新开一个同名 run**。wandb 文档里有 `WANDB_RUN_ID` + `WANDB_RESUME=allow` 环境变量可以指定 id 并续写，但没有在 slime 上试过（slime 在线模式用的是 `mode="shared"` 多进程写同一 run）。

### 备选 B：verl 的 logger

```bash
... trainer.logger=[console,file,wandb] trainer.project_name=r1zero-qwen3-8b trainer.experiment_name=r1z-g-stage1
```

- verl 用 `trainer.project_name` 作 wandb 项目、`trainer.experiment_name` 作 run 名，entity 取环境变量 `WANDB_ENTITY`；记的就是 R1-Zero 回填里那些指标（同名），横轴是 global_step。
- 每次重启都会新开一个 run（`wandb.init` 没传 id）；想续写同一个 run 可以试 `WANDB_RUN_ID=<固定id> WANDB_RESUME=allow`（wandb 的环境变量，没实测）。
- 以上是读 verl **0.10.0.dev（commit 64aef647）** 的 `verl/utils/tracking.py` 得出的；R1-Zero 用的 **verl 0.6.1 的源码没有核对**。0.6.1 的 `trainer.logger=[console,file]` + `VERL_FILE_LOGGER_PATH` 在 F 阶段实际用过。
- 同一份 `file` 日志会在重启时被重写（`open(..., "wb")`），所以若用旁路同步器跟读它，要么每次启动换一个文件名（F 阶段的做法：文件名带启动时间，用通配符 `--jsonl "$RUN/metrics_*.jsonl"`），要么接受 sidecar 的回退处理（`--on-rewind`）。

### 怎么选

| 情况 | 用什么 |
|---|---|
| 一般情况（verl、slime 都适用） | 旁路同步器：一个 run 贯穿重启、wandb 出问题不碰训练 |
| 这台机器能连 wandb，训练很少重启，想要框架原生的全部指标 | slime `--use-wandb` / verl `trainer.logger=[console,file,wandb]`；仍保留本地 TensorBoard / file 日志作备份 |
| 连不上 wandb | 旁路同步器 `--mode auto`（自动离线），或原生的离线模式；看不到实时曲线（见下） |

不要同一个训练同时开原生 wandb 和旁路同步器写同一个项目，会出现两份 run。

## 四、连不上 wandb 的机器（部分 AutoDL 区域 api.wandb.ai 返回 403）

先在训练机上 `python tools/wandb_kit/sidecar.py --check`：看到 `连通：api.wandb.ai → 403` 就是被挡了。

这种情况下**看不到实时曲线**，只能隔一段时间拿回来补传：

1. 训练机上照常跑旁路同步器（`--mode auto` 会自动写离线目录 `~/.wandb_kit/sidecar_offline/<run-id>/`）。
2. 想看时，把这个目录打包拷到 Mac（JupyterLab 下载、`scp` 等），在 Mac 上：
   ```bash
   wandb sync <拷回来的目录>/wandb/offline-run-*
   ```
3. 一个 run 一旦转成离线，sidecar 之后都写离线（即使网络恢复），避免在线数据和还没 sync 的离线数据交错。离线数据 sync 完之后，想让它重新试在线：重启 sidecar 时加 `--reset-mode`。

也可以用代理：wandb 支持 `HTTPS_PROXY` 环境变量；verl 还有 `trainer.wandb_proxy`（0.10.0.dev 源码里有，0.6.1 未核对）。

### 训练机开机后：把 Text-to-SQL v2 的全量数据补到同一个 run

v2 回填目前只有 5 列精简表。训练机上还有 `v2/results_export/train_curves_full.csv` 和各 run 的 TensorBoard 事件 `ckpt/<run>/tb`。拷到 Mac 后：

```bash
python tools/wandb_kit/backfill.py --only t2s_v2 --t2s-v2-full train_curves_full.csv \
    --t2s-v2-tb cost_s1=tb_cost_s1 --t2s-v2-tb cost_s2=tb_cost_s2 \
    --t2s-v2-tb nocost_s1=tb_nocost_s1 --t2s-v2-tb nocost_s2=tb_nocost_s2
```
- 全量表需要 `run`（c1/cost_s1 这类名字都认）和 `step` 两列，其余数值列记成 `full/<列名>`；TensorBoard 标量记成 `tb/<tag>`（纯 Python 读取，不需要装 tensorboard）。
- 已经上传过的 run 会**追加**这些数据（不能按步回写，所以以 `train_step` 为横轴对齐；图表默认就用 `train_step`）。如果 v2 还没上传过，它们会直接和精简表合并成一份。
- 全量表的列名是按"和精简表同样有 run、step 两列"假设的，没见过原文件；不对的话脚本会报出实际表头。
- 也可以不用本工具，直接 `wandb sync --sync-tensorboard <tb目录>`，但那会另建一个 run，不会并到同一个 run。

## 五、文件

| 文件 | 内容 |
|---|---|
| `backfill.py` | 回填命令行 |
| `sidecar.py` | 旁路同步器命令行 |
| `sources.py` | 三个数据源 → 每个训练一个 run 的整理规则（段落划分、步的换算、config、summary、表格） |
| `wkcommon.py` | 幂等上传、登录 / 连通预检、dry-run 打印 |
| `tbreader.py` | 不依赖 tensorboard 包的事件文件读取（只取标量） |
| `data/t2s_v2/` | v2 的精简逐步表、训练中评测、事后评测数字（`SOURCES.md` 写了出处） |
| `tests/` | 单元测试（`fake_wandb.py` 是假的 wandb 模块） |

本地文件（都在 `~/.wandb_kit/`，可随时删）：`runs/`（在线时 wandb 的本地缓存）、`offline/`（回填的离线导出）、`backfill_state.json`、`sidecar/<run-id>.json`（旁路同步进度）、`sidecar_offline/`。

运行测试（不需要 wandb 包、不需要网络）：

```bash
pip install pytest
python -m pytest -q tools/wandb_kit/tests        # 在仓库根目录：21 项通过
```

## 六、没有验证过的部分

- **没有真正上传过**：云端没有 wandb 包、连不上 wandb。上传逻辑只在假的 wandb 模块上测过；真 wandb 的这些行为是按文档 / 经验写的，没实测：
  - `resume="allow"` 续写时 `run.summary` 能读回上次的值、`run.step` 是"最后一步 + 1"（幂等判断靠这两样）；
  - `define_metric("*", step_metric="train_step")` 让所有图默认以 `train_step` 为横轴；
  - 把表格并进最后一步（`run.log({表}, step=最后一步)`）；
  - 不同 wandb 版本的 `wandb.Settings(init_timeout=…, console=…)` 参数（不兼容时自动不用）。
- **离线 run 与在线 run 同 id 时的 `wandb sync` 合并**：sidecar 先在线、中途断网转离线（同一个 id）时，之后 sync 离线数据能否接到在线那部分后面，没实测。
- **verl 0.6.1 源码没有核对**；关于 verl logger 的说法来自 0.10.0.dev 源码和 R1-Zero 的实际命令。
- **slime 原生 wandb 没在机器上跑过**；参数和记录的指标是读 79aa41a8 源码得出的。`WANDB_RUN_ID` / `WANDB_RESUME` 环境变量对 slime、verl 是否生效没实测。
- **v2 的全量表和 TensorBoard 补传**：读取器用自己造的事件文件测过，没用真实的 slime TensorBoard 文件测过；全量表的列名是假设。
- **数据缺口**：R1-Zero 第三轮 D 的第 156 步只有完整评测、没有训练指标行；E（蒸馏 SFT）没有逐步 loss；v1 的 `turns_frac_*` 等列有空值（没写入，不当 0）；v2 只有 5 列精简表；geo3k 的训练（`results/qwen3vl_geo3k_grpo_v1/train_metrics_round*.csv`）不确定当时是否上过 wandb，这次没有回填。
