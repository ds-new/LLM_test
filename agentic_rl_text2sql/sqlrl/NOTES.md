# arl_fw NOTES（进度记录；被打断后以此为准）

## 2026-11-26 预研阶段（云端，无 GPU，未上机，未用浏览器）
- [x] 读 ARL_BRIEF.md；slime 79aa41a8：customization.md、retool/search-r1/tau-bench/fully_async 例子、types.py、batch_builder.py、loss.py、ppo_utils.py、cp_utils.py、dp_schedule.py、sglang_rollout.py、ray/rollout.py、actor.py、arguments.py
- [x] 结论：按轮信用分配可做，不改 slime（方案 S：每轮一个样本 + 自定义奖励后处理）。依据与备选见 DESIGN.md 第 1 节
- [x] 读数据智能体的 SPIDER_EVAL_SPEC.md v1 / spider_exec.py / prep_spider.py，对齐：canonical 比较、ORDER BY 正则、行数上限 10 万、errors="ignore" 解码、schema_ddl 格式、数据字段
- [x] 代码：sql_env.py、result_match.py、prompting.py、episode.py、generate_sql.py、rewards.py、sqlrl_config.py、eval_sql.py、run_sql_rl.sh、check_template.py、spec_adapter.py、alt_token_channel.py
- [x] 测试 94 个全部通过（`cd /home/claude/arl/work/sqlrl && python3 -m pytest -q tests`，约 2.6 s）
- [x] DESIGN.md

## 待决策智能体批准（批准后冻结）
- Φ 定义（列 F1 × 行 F1）、系数（r_nosubmit=-0.1，b_exec=0.02，b_phi=0.045，λ=0.4，γ=1，ρ=0.4）
- 优势归一化 `adv_norm=mean`（三组相同）与学习率
- 三组都用 segment 模式（或 A/B 不拆以省算力）
- 提交方式 submit_sql 工具、N=6、训练数据用 *_nonempty 还是全量

## 上机后要做（按 DESIGN.md 第 7 节）
- [ ] 拷贝 sqlrl/ 到 /root/autodl-tmp/arl/sqlrl/，在机器 Python 环境里跑 `pytest -q tests`（有真 torch 时桩不会装上）
- [ ] check_template.py（模板、特殊 token、增量分词、SGLang 是否返回停止 token）
- [ ] eval_sql.py 基线 → 轮数直方图定 N
- [ ] segment true/false 吞吐对比 → 定 S 或 T
- [ ] DRY_RUN=1 核对命令行，再由训练智能体启动

## 备注
- 早期测试运行在 /home/claude/arl/slime 下生成了 8 个 `__pycache__` 目录（import slime 时的字节码缓存），已删除（只删比 ARL_BRIEF.md 新的；原有 3 个未动）。之后 conftest 设置 `sys.dont_write_bytecode=True`，测试不再往 slime 目录写任何东西。

## 2026-11-26 14:00–14:40 上机核对（新机器 3c7k-d131a3e7；只用 CPU，未碰显卡/SGLang/Ray，未停任何进程）
机器路径：代码 `/root/autodl-tmp/arl/sqlrl/`；测试用 pytest 装在私有目录 `/root/autodl-tmp/arl/sqlrl_tools/pylib`（`pip --target`，**没有改 slime 环境**），环境脚本 `sqlrl_tools/fw_env.sh`；所有结果 `/root/autodl-tmp/arl/state/fw/`。
上传方式：xz+base64 经 contents API 分块上传，tar 解包后逐文件 md5 清单与云端一致（33 个文件，清单 md5 c17a199e…）。

### 1. 同步与单元测试 —— 通过（实测）
- 机器 slime 环境（真 torch 2.13、slime 79aa41a8 源码 `/root/arl_env/src/slime`）：`pytest tests` **96 passed**（含 spec 对齐用机器上的 datakit/spider_exec、启动脚本测试用机器上的 slime_launch_lib.sh，无 skip）。日志 `state/fw/pytest_sqlrl.log`。
- datakit：**54 passed、0 skipped**；原先因缺 `../sqlrl` 跳过的 `test_eval_sql_resolves_db` 现在跑过（`state/fw/pytest_datakit.log`）。

### 2. 聊天模板（真实 tokenizer，transformers 5.12.1）—— 通过，prompting.py 无需修改（实测）
- `check_template.py`：render_qwen3 与 apply_chat_template 4 种对话逐字符相同；特殊 token 均为单 token：<|im_start|>151644 <|im_end|>151645 <tool_call>151657 </tool_call>151658 <tool_response>151665 </tool_response>151666；增量分词=整段分词（496=496）。
- 新脚本 `onmachine/check_generate_real.py`：用**真实 tokenizer + 真实 Spider 样本与库**驱动 `generate_sql.generate`（脚本化策略 7 种：执行后提交、正文+报错+提交、一轮两个调用、6 轮只执行不提交（含最后一轮提醒）、纯文本、Unicode/引号/反斜杠、JSON 格式错），train 70 条 + dev 35 条共 105 条轨迹：
  整条 token 解码 == apply_chat_template(等价 OpenAI 消息, tools=TOOLS) **105/105**；每次发给 /generate 的上下文 == apply_chat_template(前缀, add_generation_prompt=True) **105/105**；token 序列 == 整段一次性分词 **105/105**；mask/logprob 对齐 105/105。
- 停止符：eos_token=<|im_end|>(151645)，generation_config eos=[151645,151643]，pad=<|endoftext|>(151643)。模板从不输出 <think>（词表里有 151667，模板不用）。slime 默认采样参数 `no_stop_trim=True`、`stop_token_ids=None`（用模型 eos）。**SGLang 是否在 output_token_logprobs 中返回停止 token：未验证（需显卡）**。

### 3. 环境干跑（真实数据 v2，不调模型）（实测；`onmachine/env_dryrun.py`）
a) 标准答案策略（第 1 轮 submit 金标 SQL），train_nonempty 6037 / val_nonempty 696 / dev 1034 / test 2147 共 9914 条 × A/B/C：**不一致 0 条**，分数全部等于闭式值（A=1、B=1.065、C=1.4）；我们执行器结果按数据智能体 `spider_exec.result_hash` 计算与清洗时的 `gold_result_hash` 比对 **9914/9914 一致**；无截断。金标执行 p50 0.25 ms、p99 7 ms（train）、最慢 0.98 s（train_spider-03661）。
b) 坏策略各 500 条（train_nonempty 抽样，seed 0），闭式值偏差最大 4e-17，C 的望远镜恒等式（Σr_t=R，G_t=R_out+λ(Φ_K−Φ_{t−1})）偏差最大 4e-17：
   | 策略 | A | B | C |
   |---|---|---|---|
   | 纯文本不提交 | −0.1 | −0.1 | −0.1 |
   | 提交语法错误 | 0 | 0 | 0 |
   | 提交 SELECT 1 | 0（7/500 判对） | 0.020–0.035 | 0–0.13 |
   | 先执行金标再提交语法错误 | 0 | 0.065 | 0 |
   | 金标执行 6 轮不提交 | −0.1 | **0.29** | 0.30 |
   | 金标执行 5 轮 + 提交语法错误 | 0 | **0.325** | 0 |
   | 金标执行 5 轮 + 提交"反序 ORDER BY"（Φ=1 但错，38 条可构造） | 0 | **0.39（=上限）** | 0.40 |
   | 直接提交金标 | 1 | 1.065 | 1.4 |
   | 金标执行 5 轮 + 提交金标 | 1 | **1.39** | 1.4 |
   结论：B 中错误轨迹最高 0.39 < 任何正确轨迹的最低 1.065，**不会超过正确轨迹**；但 B 在"都答错"的组里刷执行可拿 0.29–0.39（相对 0），在"答对"的组里多刷 5 轮可多拿 0.325（1.39 vs 1.065）——组内基线下这两种都会被强化，B 预计学出更长的轨迹。C 刷不了（1.4 与直接提交相同）。
c) 只读保护（库 baseball_1，最大表 fielding 170,526 行）：35 条写/管理/越权语句**全部被拒**（not_select / not_authorized / multi_statement / no such function），库文件 md5、目录列表、mtime 都不变，未生成任何文件。**纵深**：只靠 `mode=ro + query_only` 时 ATTACH 会**新建文件**、`VACUUM INTO` 能写出整库副本、PRAGMA writable_schema 可执行；去掉首关键字过滤只留 authorizer+query_only+ro 时只有 REINDEX（无索引可重建时为空操作）通过。超时：三表笛卡尔积 5.003 s 中断、递归 CTE 5.003 s 中断；行数上限：两表笛卡尔积（2.9e10 行）0.19 s 截断在 100,000 行。16 条轨迹 ×6 轮并发同库 96 个查询：错误 0、与串行结果不一致 0、预期的 4 个超时都发生，库 md5 不变。
d) 吞吐（单进程，2000 条金标查询，不走缓存）：单线程 315 q/s（含最慢 1% 在内；p50 0.24 ms、p90 0.64 ms、p99 23 ms、最大 1.5 s）；去掉最慢 1% 后 1115–1219 q/s。8/16 线程**不提高吞吐**（GIL，CPU 时间反而 ×4），但把最慢 1% 的墙钟从 3.8 s 降到 1.5 s。缓存命中（奖励函数复用已执行结果）0.8 µs/次。估算：每步 256 条轨迹 × ~3 次查询 ≈ 800 次 ≈ 1–3 s CPU，分散在生成期间 → **环境不是瓶颈**（生成预计数十秒/步，GPU 上再测）。
   据此改了默认值：progress handler 每 2000 → 100,000 条 VM 指令检查（超时精度实测 1.001 s，GIL 唤醒少 50 倍）；线程池 32 → 16（`sqlrl_sql_workers: 16`，三组相同）。

### 4. slime 钩子核对（读 /root/arl_env/src/slime = 云端同 commit 的代码 + 机器上 96 个测试用真实 slime 代码跑通）
- 签名一致：`generate(args, sample, sampling_params, evaluation=False)`（slime 只在签名里有 evaluation 时才传；无 `abort_mode` → 服务器级中止，我们在 finish=abort 时返回 ABORTED）；`--custom-rm-path` 对 list[Sample] 走 `batched_async_rm`（必须批量接口，我们支持）、eval 走单样本 `async_rm`；`--custom-reward-post-process-path (args, samples) -> (raw, rewards)` 完全替换默认 GRPO 归一化（batch_builder.py:207-209），`rewards_normalization/grpo_std_normalization` 不再起作用；`--custom-config-path` 逐键 setattr 到 args；eval 用 `--eval-reward-key correct`。
- 未使用（如实记录）：`--custom-convert-samples-to-train-data-path (args, samples)->dict`、`--loss-type custom_loss` + `--custom-loss-function-path`、`--custom-advantage-function-path (args, rollout_data)->None`（训练端、每个 DP rank 只见本 rank 样本）——方案 S 不需要。
- 按轮拆样本的副作用：
  - batch 组装/分步：`dp_schedule` 按 rollout_id 把兄弟片段放进同一训练步；损失分母 `rollout_mask_sums` 按整条轨迹 → 每条轨迹等权（测试核对）。
  - 优势分组：我们按 group_index（=题目）分组、按 rollout_id 去重求组均值 → 不会把片段当独立轨迹（测试核对）。rollout_id 取 `sample.index`，slime data_source 中全局唯一。
  - 日志：slime 的 `zero_std/*` 按 group_index 统计（正确）；`advantages/log_probs` 用 rollout_mask_sums 正确平均；但 **`rollout/raw_reward`、`rollout/rewards`、`response_len/*` 按片段平均（多轮轨迹权重更大）——有偏**。已新增 `--custom-rollout-log-function-path rewards.rollout_log`：每步按**轨迹**记 `sqlrl/acc, submitted, score, outcome, phi_final, exec_ok_rate, n_turns, n_tool_errors, truncated, turns_frac_k, segments_per_traj` 到 tensorboard，返回 False 保留 slime 默认日志（新测试 `test_trajectory_metrics_count_each_trajectory_once`）。分析智能体应以 sqlrl/* 为准。
  - 数据加载：不加 `--apply-chat-template` 时 sample.prompt 是问题字符串，metadata 原样挂上；默认 `--rollout-data-transport object-store`，嵌套 list[Sample] 支持。
- 偏差：无需改动生成/奖励钩子。

### 5. run_sql_rl.sh 重写 —— DRY 通过（实测）
- 复用 `scripts/env/slime_launch_lib.sh`（与 retool_smoke.sh 相同：隔离 Ray，按 ARL_RAY_TAG 只停自己的进程；无 pkill/ray stop/wandb；`--attention-backend auto`；`--no-save-optim --no-save-rng`，续训 `--no-load-optim --no-load-rng`；tensorboard；全部路径在数据盘 `$ARL_ROOT/ckpt/sqlrl_<G>_s<seed>`）。默认数据 `spider_clean/train_nonempty.jsonl`、`val_nonempty.jsonl`；LR 2e-6（D3）；Ray 端口 26479/28365/20101/22000-22999（避开 retool_smoke 默认端口）。`DRY=1`（或 DRY_RUN=1）只打印。
- 机器上 DRY A/B/C：rc=0；三组命令只差各自输出路径与 run 名，YAML 只差 `sqlrl_group`；命令里所有路径存在（ckpt/dist 首次不存在 → slime 用 --ref-load，arguments.py:1985-1990）；torch_dist 已由训练智能体转换（release）。新增测试 `test_dry_command_follows_launch_conventions`。
- 推荐启动：`bash /root/autodl-tmp/arl/scripts/env/run_job.sh -n sqlrl_A -- env GROUP=A NUM_ROLLOUT=... bash /root/autodl-tmp/arl/sqlrl/run_sql_rl.sh`。

### 需要显卡的剩余检查（计划，未执行）
1. SGLang 停止 token：起 SGLang（Qwen3-4B-Instruct-2507，1 卡）跑 `check_template.py --sglang-url`，看 output_token_logprobs 末尾是否含 151645、模型是否会以 151643 结束。约 5–10 分钟。
2. 基线多轮生成冒烟 20 条：`eval_sql.py`（completions 接口，dev 20 条，贪心 + T=1 各一次）→ 轮数直方图、格式错误率、未提交率、<|endoftext|> 结尾比例，并抽 3 条整条解码人工看。约 10 分钟。
3. 三组端到端冒烟各 2–3 步（ROLLOUT_BATCH=4、N_SAMPLES=4、NUM_ROLLOUT=3、SAVE_INTERVAL=3、EVAL_INTERVAL=0）：看 sqlrl/* 日志、每步生成/训练耗时、显存峰值、检查点保存与退出后无残留进程。每组含启动约 10–15 分钟，共约 40 分钟。
4. （可并入 3）A 组 SEGMENT=1 vs 0 各 3 步，比较训练端 token 数与单步耗时（D3：超过 2 倍再议）。约 20 分钟。
合计约 1.2–1.5 小时 GPU。

### 同步状态（14:40）
- 代码（除 DESIGN.md/NOTES.md 外的 35 个文件）云端与机器逐文件 md5 一致（清单 md5 c75cd902…）；机器上 96 passed（改默认值后复跑）。DESIGN.md/NOTES.md 以云端为准，机器上是 14:05 的旧副本。
- 机器上我创建的东西：`/root/autodl-tmp/arl/sqlrl/`、`sqlrl_tools/`（pylib、fw_env.sh、run_checks.sh、speed2.py）、`sqlrl_upload/sqlrl.txz`、`state/fw/`。上传分块已删。

## 2026-11-26 16:35 起 带卡检查（决策智能体通知：显卡空闲；D8 已裁定）
开始前核对：两卡各 2 MiB、无 GPU 进程、无 ray/sglang 残留、无运行中作业。
新增/改动（云端与机器 md5 一致）：`rewards.py`（rollout_log 增加 `sqlrl/train_tokens`、`sqlrl/loss_tokens`；设环境变量 SQLRL_TRACE_DIR 时每步按轨迹写 trace.jsonl：token 序列 sha1、奖励、各轮动作——用于核对三组轨迹相同，替代会强制存优化器的 --save-debug-rollout-data）518681f4；`tests/test_e2e_fake.py`（+1 测试，云端 97 passed）；`onmachine/baseline_gen.py`（走训练同一 generate 代码通路打 SGLang /generate）d2898e44。

### 1. SGLang 停止 token【实测】（作业 fw_sglang-20261126-163740-100873，单独 SGLang dp2、mem 0.85，用完已 stop_job，显存回到 2 MiB）
- `check_template.py --sglang-url`：finish_reason={'type':'stop','matched':151645}，output_token_logprobs 末尾是 151645 → **停止 token 在返回的 token/logprob 里**（slime 默认 no_stop_trim=True），模型的停止决策会被训练，我们不必补 token。
- 基线 515 次 /generate 调用（下节）：全部 finish=stop 且末 token=151645；**从未以 151643 结束**；工具调用轮 `</tool_call>` 之后直接是 <|im_end|>（"关闭标签后还有文字"0 次）；每轮 span 末 token 都是 151645。

### 2. 基线多轮生成【实测】（val_nonempty 随机 50 题，seed 0，训练同一通路：6 轮、每轮 ≤1024、上下文 12288）
| | 贪心 50 条 | T=1.0、每题 4 条（200 条） |
|---|---|---|
| 执行准确率 | **0.44** | **0.41** |
| 提交率 / 未提交率 | 0.54 / **0.46** | 0.515 / **0.485** |
| 结尾动作 | submit 27、纯文本 23 | submit 103、纯文本 97 |
| 轮数直方图 | 1:1, 2:46, 3:3（均 2.04） | 1:3, 2:183, 3:13, 5:1（均 2.07） |
| 格式错误（每轮） | 0 | 0.0024（1 条轨迹） |
| 工具报错率 | 0 | 0.0032 |
| 常量提交比例（D8） | 0 | 0 |
| 截断 | 0 | 0 |
| 平均 token：prompt / 生成 / 工具返回 / 总 | 669 / 131 / 68 / 867（最大 2215） | 669 / 137 / 67 / 873（最大 2233） |
| 单条轨迹墙钟（并发 128，2 卡） | 均 1.8 s、p90 2.3 s；50 条批 7.2 s | 均 2.5 s、p90 3.6 s；200 条批 9.2 s |
- 主要现象：模型几乎总是"execute 一次 → 下一轮用自然语言回答"，**近一半轨迹不调用 submit_sql**（例 train_spider-04343：执行后直接写"The researchers started working on …"）。未提交在三组都是 −0.1。这正是 RL 首先要学会的行为；若改提示词强调"必须调用 submit_sql"，基线会明显变高——提示词已冻结，是否改由决策智能体定（见文末待裁定）。

### 3. 三组端到端冒烟各 3 步【实测】（作业 fw_smoke-20261126-164148-102636，succeeded；A 16:41–16:50、B –16:58、C –17:07）
设置：run_sql_rl.sh 原样，dp2（TP1、每卡 1 个 SGLang 引擎）、colocate、seed 1234、ROLLOUT_BATCH=8×N_SAMPLES=8（64 条轨迹/步）、NUM_ROLLOUT=3、SAVE_INTERVAL=3、EVAL_INTERVAL=3（评测用 val_nonempty 前 64 题）、EXTRA_ARGS=--sglang-enable-deterministic-inference、SQLRL_TRACE_DIR。汇总脚本 `sqlrl_tools/smoke_report.py`。
| | A | B | C |
|---|---|---|---|
| train.py 总耗时 | 476 s | 463 s | 445 s |
| 每步 step_time（第 0/1/2 步） | 55/46/40 s | 48/53/40 s | 42/44/39 s |
| rollout_time | 12.7/14.2/10.5 | 9.0/17.8/9.2 | 7.9/14.0/7.8 |
| actor_train_time | 23.4/12.2/12.7 | 24.8/13.5/13.0 | 21.9/11.9/13.1 |
| 训练吞吐（第 1、2 步） | 9.2k tok/s | 8.5–9.1k | 9.3–9.4k |
| 片段数（64 条轨迹） | 130/134/139 | 130/136/140 | 130/133/146 |
| 训练 token（全部片段） | 95k/113k/117k | 95k/115k/118k | 95k/111k/123k |
| sqlrl/acc | .578/.391/.469 | .578/.359/.422 | .578/.406/.359 |
| sqlrl/submitted | .734/.688/.625 | .734/.688/.531 | .734/.719/.500 |
| grad_norm | 5.6/2.0/1.3 | 5.9/2.1/2.4 | 8.0/2.7/3.1 |
| 评测 val64（训练前 → 第 3 步后） | 0.375 → 0.8125 | 0.391 → 0.797 | 0.375 → 0.859 |
| 每卡显存峰值（nvidia-smi，3 s 采样） | 81.8 / **95.1** GB | 82.1 / 82.3 | 82.1 / 83.7 |
- 无数值 NaN；除已知无害的 /freeze_gc ConnectionRefused 外无报错；三组都存盘成功（dist/iter_0000002，每组 7.6 G）；A/B 的 loss≈1e-9（只减均值的轨迹常数优势，正常），C 的 loss≈0.15（按轮优势，组内不再为零均值，正常）。
- **第 0 步三组轨迹核对**：64 题完全相同（同一 seed、同一数据顺序）；token 序列逐条比较 **62/64 三组完全一致**；其余 2 条（train_spider-03465：1707/1707/1695 token；train_spider-05448：748/749/748）只差 1 至几个 token，提交的 SQL 相同、结果相同。这是推理端残余的非确定性（开了 deterministic inference 仍有，原因可能是两个引擎间的请求分配不同），不是奖励之外的代码差异——三组走的是同一代码路径，奖励在生成之后才算。奖励按规格不同：同一条 2 轮答对的轨迹 A=1.0、B=1.13、C=1.4（各轮回报 C=[1.4, 1.0]）。第 1、2 步因为权重已不同，轨迹分别有 44–48/64 和 27–35/64 相同（预期）。
- 显存：A 组 rank1 在第 1 步训练时出现过一次 95.1 GB（97.9 GB 卡，3 s 采样只命中一次；B、C 峰值 82–84 GB）。正式训练批量更大，建议 `MAX_TOKENS_PER_GPU=12288` 或者 `SGL_MEM_FRACTION=0.5` 留余量，或先用正式批量跑 2 步看峰值。
- 收尾：每组退出时 stop_ray 都把带标签的进程停掉了；但 C 组留下 2 个孤儿进程（ray::DashboardAgent 125186、RuntimeEnvAgent 125188，父进程为 1，fd 指向 C 组 Ray 临时目录 ray/4-124350，确认是我们的），已逐个 pid 发 TERM。冒烟检查点 3×7.6 G 已删（ckpt/sqlrl_smoke 只剩日志与 trace，1.3 M），数据盘回到 82 G。

### 补充：提示词对照【实测】（17:08–17:12，作业 fw_sglang2-20261126-170838-134976，用完已 stop_job；同 50 题，seed 0）
| 版本 | 贪心 acc / 提交率 | T=1×4 acc / 提交率 |
|---|---|---|
| v1 现行提示词（重跑） | 0.44 / 0.52 | 0.395 / 0.515 |
| v2 系统提示词明确"必须以 submit_sql 结束，纯文本不计分"（`sqlrl_tools/system_prompt_v2.txt`） | 0.38 / 0.42 | 0.29 / 0.355 |
| v3 v1 + 每条工具返回末尾附"完成后请调用 submit_sql" | 0.12 / 0.16 | 0.14 / 0.21 |
结论：两种改法都更差（模型更倾向于直接用文字作答）。**不建议改提示词**，维持 v1 并冻结。共试了 2 种改法，按纪律不再继续试。冒烟里 3 步训练后 val64 从 0.38 升到 0.80–0.86，说明"学会提交"很快就能学会。

### 4. 拆/不拆吞吐对比：按决策智能体指示取消。

### 5. 预算建议（依据冒烟 64 条轨迹/步的实测外推，外推部分标"估"）
- 实测（64 条轨迹/步，稳定后）：每步 40–46 s = rollout 8–14 s + 训练 12–13 s（约 11.5 万训练 token，9.2k tok/s；按轮拆样本后每条轨迹约 1.8k 训练 token，是不拆样本的约 2 倍）+ 约 18 s 固定开销（colocate 切换、权重同步）。启动约 4.5 min/次。
- 建议每步 32 题 × 8 样本 = 256 条轨迹（与脚本默认相同）：训练约 46 万 token → 约 50 s（估）；rollout 约 20–30 s（估，生成很短，均 2.1 轮、每轮约 130 token）；加固定开销，**每步约 90–100 s（估）**。
- 训练集 6,037 题过一遍 = 189 步，约 5.0 h/组（估），三组约 15 h。
- 评测（2 卡贪心）：val64 训练中评测约 5 s → val_nonempty 696 题约 1–1.5 min（估）；dev 1,034 题约 1.5–2 min（估，独立 SGLang 下 50 题 7.5 s）。
- 建议每组 **150 步**（4,800 题，约 0.8 个 epoch，约 4 h/组，三组约 12–13 h）；**每 10 步**在 val_nonempty 上评测一次（每组约 15 次 × 约 1.5 min）；**每 25 步存盘**，只保留最新 2 个（每个 7.6 G）；dev/test 只评最终模型和按 val 挑出的检查点。三组完全相同。
- 显存：A 组冒烟有一次 95.1 GB 的峰值（rank1，训练时）。256 条轨迹/步时建议 MAX_TOKENS_PER_GPU 从 16384 降到 12288（训练会多切几个 micro-batch，耗时增加不到 10%，估）。正式开跑后前 2 步先看峰值。
