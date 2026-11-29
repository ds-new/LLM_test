# Qwen3-VL-4B × geometry3k RL 实验计划 v1

- 编写日期：2026-11-15
- 适用工程：`/root/autodl-tmp/qwen3vl_4b_geo3k_grpo`，运行目录 `/root/autodl-tmp/geo3k_runs/multiagent_v1`
- 硬件：AutoDL 2 × A800 80GB（与前 5 轮相同）
- 依据：前 5 轮的 `metrics.jsonl` / `events.jsonl` / `REPORT.md`、`analysis/checks/REPORT.md`、`teacher/SUMMARY.md`

> 说明：写计划时 AutoDL 实例已关机（Jupyter 返回 404），没能再核对 `rounds/round_4/command.sh`。下面的 verl 键名取自 `run_grpo_qwen3vl_4b_fsdp_sglang_gpu.sh` 和 `rounds/round_5/plan.json`。标了 **【需确认键名】** 的，请先在 `verl_capabilities.json` 里查到再用。

---

## 0. 目标、原则、现状

### 0.1 目标

1. **可信**：训练中的 val 和离线 val 一致；所有结论都有配对置信区间。
2. **可复现**：从基座模型开始，用一份固定配置跑一次，结果能复现第 4 轮的水平（dev 差距 ≤ 1.5 个点）。
3. **更好**：在干净 test（297 题）和分布外评测上，明显超过第 4 轮（配对 95% CI 下界 > 0）。

### 0.2 原则（研究机构的常规做法）

- 评测先行：评测不统一，不开始训练。
- 先提速，再做实验：吞吐决定能做多少个对照实验。
- 一次只改一个变量；先用短实验筛选，再用多种子确认，最后才做完整训练。
- 用 dev 选模型，干净 test 只在最终报告时测一次。
- 每个实验事先写好假设、指标、判定标准，结果写进总对照表。

### 0.3 现状（起点）

| 模型 | dev(val) mean@4 | test mean@4 | 干净 test 297 题 | MathVerse | 备注 |
|---|---|---|---|---|---|
| 基座 Qwen3-VL-4B-Instruct | 48.42 | 49.79 | 53.76 | 44.61 | 36% 截断 |
| 第 3 轮最佳 | 56.42（离线）/ 64.5（训练中） | 61.65 | – | – | **两种口径差 8 个点** |
| 第 4 轮最佳 step 32 | 64.25 | 65.72 | 66.73 | 55.81 | 当前最佳 |
| 第 5 轮最佳 | 63.75 | – | – | – | 熵 0.58→0.79，没有提升 |

主要问题：评测口径不一致；最佳模型是第 1→3→4 轮接力训出来的（换过数据，优化器状态也重置过），无法复现；L3 offload + SDPA 让每步要 400–580 秒；更新太保守（`ppo_kl`≈1e-4，`clipfrac`≈3e-4）；第 3 轮以后熵一直在涨。

---

## 阶段 E：统一评测（预计 1–2 天，约 6 GPU 小时）

### E1 训练中 val 与离线 val 一致性

- **目的**：找出第 3 轮"训练中 64.5 / 离线 56.4"、第 4 轮最后检查点"62.25 / 57.42"这两处差距的来源。
- **做法**
  1. 拿 `rounds/round_4/best_hf`，用 verl 只做验证（`trainer.val_only=True`，`val_before_train=True`，`total_epochs=0`）测一次，再用 `evaluate_geo3k.py` 按相同参数（T=1.0，n=4，3072 token）离线测一次。
  2. 存下两边每题的完整 prompt（含 `<image>` 位置、chat template 渲染后的文本）和图像经过 processor 后的尺寸（`image_grid_thw`），逐题 diff。
  3. 如果有差距，按下面顺序逐项排查，一次只把一项改成和训练一致：
     - 图像预处理：`min_pixels` / `max_pixels`、`max_image_side=1024` 的缩放是在转换数据时做，还是在加载时做；
     - chat template：`best_hf` 里多出来的 `chat_template.jinja` 和基座不一样（export_check 已标出）；
     - 生成参数：`top_p`、`top_k`、`repetition_penalty`、停止 token、`generation_config.json`（也和基座不一样）；
     - 判分器版本（reward_fn 有 `.bak21`，评估有 `old_grader_backup`）；
     - 推理引擎：verl 内 rollout 用 vLLM，离线 vLLM 版本 / dtype 是否一致。
  4. 还没删的话，用同样流程复测第 3 轮钉住的 step 40 检查点。
- **产出**：`analysis/E1_consistency.md`，列出每一项的差距和最后修正了什么。
- **通过标准**：同一检查点，两种口径的配对差距 |Δ| ≤ 1.5 个点，且逐题一致率 ≥ 90%（采样的随机性另算）。

### E2 扩充并冻结 dev 集

- **目的**：300 题 mean@4 的噪声大约 ±2–3 个点，分辨不出 1–2 个点的改进。
- **做法**
  1. 从 GeoQA、ViRL 里取**没进过任何训练文件**的题，用 `checks/leak_check.py` 对 geometry3k test 和所有训练 parquet 去重（比较图像哈希 + 文本），取 700 题，答案限定为数值或可判分的表达式。
  2. `dev_v1 = geometry3k val 300 + 上面 700 题`。分子集单独报告：`dev_geo3k`（300）、`dev_ext`（700）。
  3. 记下文件 sha256，写进 `data/frozen/README`，以后不再修改。
- **通过标准**：dev_v1 与 test 的重合为 0；基座在 dev_v1 上 mean@4 的 bootstrap 95% CI 半宽 ≤ 1.5 个点。

### E3 评测套件和统计工具

- 新建 `eval_suite.sh <model> <tag>`，固定输出这些：
  | 评测 | 参数 | 用途 | 频率 |
  |---|---|---|---|
  | dev_v1 | T=1.0，n=4，3072 token | 选模型、对照实验判定 | 每个候选 |
  | test_clean（297） | T=1.0，n=8 | 最终报告 | 每个阶段的最终模型，**只测 1 次** |
  | test_full（601） | T=1.0，n=8 | 和以前的数字对齐 | 同上 |
  | MathVerse testmini | n=4 | 分布外 | 每个阶段的最终模型 |
  | 空白图 | n=8 | 确认模型有没有在看图 | 每个阶段的最终模型 |
- 新建 `stats/paired.py`：输入两份 `*_samples.jsonl`，输出逐题差的均值、paired bootstrap 95% CI（10k 次重采样）、修复数 / 弄坏数、符号检验 p 值。
- **判定规则（后面所有阶段通用）**：A 优于 B，当且仅当 dev_v1 上配对 CI 下界 > 0；如果是 1–2 个种子的短实验，要求方向一致且平均提升 ≥ 1.0 个点。

### E4 修改选模和早停逻辑（`multiagent/decision_agent.py`、`trainer_agent.py`）

- `pin_best`：从"比上次高就钉住"改为"连续两次验证的滑动平均创新高，且比当前最佳高出 1.0 个点以上"；同时每次保存都保留轻量的 HF 导出（或只存 actor 权重），选模型留到训练结束后用 dev_v1 离线做。
- 早停：改为"连续 3 次验证低于最佳，且差距超过 CI 半宽"。
- 训练中的验证改用 `dev_geo3k`（300 题，n=4）。dev_v1 全集只在离线跑。

---

## 阶段 S：吞吐与基础设施（预计 1 天，约 4 GPU 小时）

| 编号 | 动作 | 验证方法 | 通过标准 |
|---|---|---|---|
| S1 | 装好与 torch 2.9.0+cu128 / Python 3.12 匹配的 flash-attn（`autodl-tmp/flash_attn.whl` 很可能就是之前版本不匹配的那个） | `python -c "from flash_attn import flash_attn_func"`；训练日志里不再出现 `use_sdpa` 决策 | 恢复 `use_remove_padding=True` |
| S2 | 重新探测显存级别：L0、L1、L2 各跑 5 步（3072 上限，实际平均约 1100 token） | 记录 `actor/perf/max_memory_allocated_gb`、`timing_s/step` | 找到不 OOM 的最低级别，目标 L1 |
| S3 | 扩大 batch：`train_batch_size` 32→128，`n_samples` 8 和 16 各试一次，`ppo_mini_batch_size`=32 | 每千条 rollout 的耗时、`perf/throughput` | 每千条 rollout 耗时 ≤ 现在的 50%（现在 512 条约 450 秒） |
| S4 | 打开 rollout logprob 记录，监控训推不一致：`actor_rollout_ref.rollout.calculate_log_probs=True` **【需确认键名】** | 日志里出现训推不一致指标 | 能看到 \|Δlogp\| 和比值分布 |
| S5 | 磁盘：`*_samples.jsonl` 这类文件加起来不到 1GB，占空间的主要是不再需要的检查点和 `best_hf` 导出（每份约 8.9GB）、`/root/autodl-tmp/models` 下的 32B 教师权重（约 65GB，T 阶段之后可移到别处）；目标是能保存 1 份带优化器的检查点 | 数据盘剩余空间 | 剩余 ≥ 70GB，`save_optimizer=true`、`keep_ckpts=1` |

> S5 涉及删文件，执行前先列清单确认。

---

## 阶段 R：从基座复现（预计 1 天，约 12 GPU 小时）

### R0 基线复现

- **配置**：dapo_geo（`use_kl_loss=False`，`clip_ratio_low=0.2`，`clip_ratio_high=0.28`，`loss_agg_mode=token-mean`，`norm_adv_by_std_in_grpo=True`，lr 2e-6，`max_response_length=3072`，`GEO3K_NOBOX_PENALTY=0.5`，`GEO3K_STRICT_BOXED=1`，`GEO3K_FORMAT_BONUS=0`），加上 S 阶段确定的显存级别和 batch。
- **起点**：基座 `/root/autodl-tmp/qwen3_vl_4b`（不再从第 1 轮的 best_hf 开始）。
- **数据**：geo3k clean train + GeoQA。用**基座**采样 8 次的通过率重新过滤，保留 0 < p < 1 的题，再随机保留 10% 的全对题作锚点。全错题先保留（D 阶段再处理）。冻结成 `train_R0.parquet`。
- **长度**：按步数定，不按时间定：约 150 步（大约 3 个 epoch），每 10 步保存一次。
- **种子**：seed 0（第二个种子放到 A 阶段确认时再跑）。
- **通过标准**：最佳检查点在 dev_geo3k 上 ≥ 第 4 轮离线值（64.25）− 1.5；没达到就先查原因（数据过滤口径？batch 变大后需要更高的学习率？）。
- **产出**：R0 训练曲线（score、熵、长度、截断率、clipfrac、ppo_kl、grad_norm、dev），这是后面所有对照实验的基线。

---

## 阶段 A：对照实验（预计 4–5 天，约 40 GPU 小时）

### A.0 统一设定

- **起点**：基座模型（和 R0 相同），每个实验 60 步（约为 R0 的 40%，足够看出趋势），只改表里那一项。
- **先筛选**：每个实验 1 个种子。**再确认**：前 3 名加 R0 各补一个种子（seed 1）。
- **记录**：每个实验一个 `exp_id`（如 `A1a_mb32`）、一份配置 yaml、代码 commit hash。结果写进 `experiments.csv`：exp_id、改动、step、dev_geo3k、dev_ext、熵（首/末）、平均长度、截断率、每步秒数、结论。

### A.1 实验清单

| 编号 | 改动（相对 R0） | 假设 | 主要看 |
|---|---|---|---|
| A1a | `ppo_mini_batch_size` 128→32（每步更新 4 次） | 现在更新太保守，多更新几次能加快学习 | dev 上升速度、`ppo_kl` 到 1e-3 量级、`clipfrac` 到 1e-2 量级 |
| A1b | lr 2e-6 → 4e-6 | 同上，换一种加大更新力度的方式 | 同上，加上 grad_norm 是否稳定 |
| A1c | `ppo_epochs` 1→2 | 同上 | 同上 |
| A2a | `use_kl_loss=True`，`kl_loss_coef=0.001`（`low_var_kl`） | 加一个小 KL 能抑制熵漂移，同时不明显拖慢学习 | 60 步内熵的变化 ≤ 0.05；dev 不比 R0 低 |
| A2b | `clip_ratio_high` 0.28→0.24 | 熵上涨来自 clip-higher | 熵曲线 |
| A3 | 动态采样：每一步过滤掉组内全对或全错的题，再补采，直到 batch 填满（DAPO 的 dynamic sampling；verl 里是 `algorithm.filter_groups.enable=True, metric=acc` 一类配置 **【需确认键名】**，0.8.0 可能在 `recipe/dapo` 里） | 有效梯度比例更高，学习更快 | dev 和每步耗时（补采会变慢） |
| A4a | 数据只用 geo3k | 看 GeoQA 有没有用 | dev_geo3k 和 dev_ext 分开看 |
| A4b | geo3k + GeoQA + ViRL（同样按通过率过滤） | 第 5 轮变差是 ViRL 数据造成的吗？ | 同上，加上熵 |
| A5 | n 16→8，batch 加倍（rollout 总数不变） | 题目更多样比每题采样更多次更有效 | dev |
| A6 | 截断惩罚 0.5 → DAPO 的软超长惩罚（2560–3072 token 之间线性扣分） | 惩罚更平滑，不会逼着回答过短 | 长度分布、dev |

> 如果 A1 某一项明显胜出，A2–A6 都在它的基础上做，这样更省算力。

### A.2 合并

- 把各组里的胜出项合在一起，得到配方 `R1`。从基座跑一次完整训练（约 150 步），2 个种子。
- **通过标准**：R1 在 dev_v1 上配对 CI 下界 > 0（对比 R0）。

---

## 阶段 T：数据清洗与教师蒸馏（预计 4 天，约 30 GPU 小时）

### T0 标注清洗（CPU 加人工，约半天）

- 从 `teacher/teacher_unsolved.json`（222 题）和第 4 轮 8 次全错的题（352 题，两者有重叠）中随机抽 100 题。人工看图、看标准答案，分成四类：标注错误 / 图有歧义或缺信息 / 模型真不会 / 判分器误判。
- 按比例推到全体：标注错误超过 15% 的话，用 32B 和 4B 的一致性做自动筛选（两者都在同一个答案上很一致、却和标注不同的，判为疑似错标），清洗后得到 `train_clean_v2`。
- 判分器误判的，补进 `reward_fn_geo3k.py` 的测试用例（architect 的 `reward_selftest`）。

### T1 SFT（用已有的 `sft_qwen3vl.py`）

- **数据**：`sft_teacher_hard.jsonl`（629 条 / 363 题）+ 从 `sft_self_balanced.jsonl`（3668 条）里取约 1300 条，教师数据与自身数据约 1:2，防止遗忘。
- **超参（起点）**：lr 1e-5，cosine 衰减，warmup 3%，1–2 个 epoch，冻结视觉编码器（数据量小，避免破坏感知能力），最大长度 4096。
- **检查**：SFT 后 dev_v1 不比第 4 轮 / R1 低超过 1 个点；回答长度和熵不出现突变；难题子集上 pass@8 明显上升。
- 教师答案只保留了 `</think>` 之后的部分，中位数 1416 字符，比 4B 自己的解答（2376）短。要留意 SFT 之后长度是否大幅变短，导致 RL 开头的截断率和熵异常。

### T2 D 和 B 对比（同样的 GPU 时间，各 12 小时）

| 方案 | 流程 | 数据 |
|---|---|---|
| D | T1 的 SFT 模型 → R1 配方做 RL | train_clean_v2（含难题） |
| B | 基座（或 R1 起点）→ R1 配方做 RL | 相同数据 |

- **主要指标**：dev_v1；难题子集（585 题里留出 100 题不训练，作为 hard-dev）的 pass@8；最终在 test_clean 上测一次。
- **可选**：D 明显胜出的话，让 32B 在更多中等难度题（通过率 3/8–5/8）上采样，扩大 SFT 数据。参考成本：585 题 × 4 次采样用了 352 分钟。

---

## 阶段 F：错误分析（和 A、T 并行，人工为主）

- 对象：第 4 轮在 test 上采样 32 次都没解出的 46 题；R1 在 dev_v1 上的错题里随机抽 100 题。
- 写 `tools/dump_errors.py`，把每题的图、题目、标准答案和 2 条模型解答渲染成一个 HTML 页面，方便人工看。
- 分类：看图错误（读错数值、认错图形、看漏条件）/ 推理错误 / 计算错误 / 格式或判分问题 / 标注问题。
- **决策**：看图错误超过 40% 的话，单独开一条线：在 prompt 里加"先描述图中已知条件"的步骤，或者补充视觉对应关系类数据（如"图中 ∠ABC 标的是多少"这类短问答）。分辨率扫描已经说明不是分辨率的问题。

---

## 阶段 Final：最终训练和报告（约 1 天，约 15 GPU 小时）

1. 用确定下来的最佳流程（R1 或 D）从头完整跑一次，2 个种子。
2. 用 dev_v1 离线选检查点（每个种子各选一个）。
3. 在 `eval_suite.sh` 上全部跑一遍，test_clean 只测这一次。
4. 报告内容：
   - 主表：dev_v1 / test_clean / test_full / MathVerse（含分项）/ 空白图；均值 ± 95% CI，2 个种子都列出来；
   - pass@k 曲线（k=1…32）；
   - 对照实验表（`experiments.csv` 的整理版）；
   - 训练曲线；
   - 错误分类结果；
   - 已知局限：MathVerse 填空题提升很小、立体几何弱、test 只有 49% 是干净题。

---

## 预算与时间表

| 阶段 | 内容 | GPU 小时（2×A800 整机） | 日历时间 |
|---|---|---|---|
| E | 评测统一、dev 扩充、统计工具 | ~6 | 1–2 天 |
| S | flash-attn、显存级别、batch、磁盘 | ~4 | 1 天 |
| R | R0 复现 | ~12 | 1 天 |
| A | 筛选 ~9 个实验 × 3h + 确认 4 个 × 3h + R1 完整训练 2 个种子 | ~40 | 4–5 天 |
| T | 清洗、SFT、D/B 各 12h | ~30 | 4 天 |
| F | 错误分析 | ~1 | 并行 |
| Final | 完整训练 2 个种子 + 全套评测 | ~15 | 1–2 天 |
| **合计** | | **~110** | **约 2.5 周** |

> 每步耗时按 S 阶段目标（每千条 rollout ≤ 450 秒）估算。S 阶段结束后按实测值重新算一次。

---

## 监控与自动停止规则（写进 trainer_agent）

| 信号 | 阈值 | 动作 |
|---|---|---|
| 熵 `actor/entropy` | 20 步内上涨 > 0.1，或绝对值 > 0.9 | 报警；连续 2 次就停止，标记为"熵漂移" |
| 截断率 `response_length/clip_ratio` | > 5%，持续 5 步 | 报警 |
| `actor/grad_norm` | > 1.0，10 步内出现 ≥ 3 次 | 报警，检查数据和学习率 |
| 训练 score | 20 步滑动平均下降 > 0.05 | 报警 |
| dev_geo3k | 连续 3 次低于最佳，且差距超过 CI 半宽 | 停止 |
| 训推不一致 | 比值 > 2 的 token 超过 0.1% | 报警，考虑截断重要性采样（TIS） |
| 每步耗时 | 比前 10 步中位数高 50% 以上 | 报警（可能是 offload 换页、IO 或长尾回答） |

另外，每 20 步从 rollout 里随机抽 5 条，存进 `rounds/<exp>/samples_stepN.md`，人工看一眼。研究机构很重视定期读样本。

---

## 实验记录规范

- 目录：`geo3k_runs/<exp_id>/`，内含 `config.yaml`（完整超参、数据文件 sha256、代码 commit）、`metrics.jsonl`、`eval/`、`NOTES.md`（事先写假设和判定标准，事后写结论）。
- 代码进 git：每个实验开跑前提交一次，不再用 `.bakNN` 备份文件。
- 总表 `experiments.csv`：每个实验一行，结论写"采纳 / 否决 / 不确定"，不确定的写清原因。

---

## 风险与待确认事项

1. **verl 0.8.0 的键名**：动态采样、rollout logprob 记录、val_only 等配置，先在 `verl_capabilities.json` 里确认。
2. **R0 复现不出第 4 轮的水平**：可能原因是接力训练里有偶然因素，或者大 batch 需要相应调高学习率。先在 A1 组里一起确认。
3. **磁盘**：4B 检查点带优化器约 50GB，不清理的话保存不了优化器状态，崩溃续训时 Adam 状态会重置。
4. **E1 查不出差距原因**：如果查不出，就以离线评测为准，训练中的验证只用来看趋势。
5. **算力超支**：A 阶段先跑 A1、A2、A3 三组（最可能有收益），A4–A6 视预算再决定。
