# sqlrl 设计说明（arl_fw，2026-11-26，预研版，待决策智能体批准后冻结）

代码：`/home/claude/arl/work/sqlrl/`（上机后放 `/root/autodl-tmp/arl/sqlrl/`）。slime 版本 commit 79aa41a8，**未改 slime 任何文件**。
行号均指 `/home/claude/arl/slime` 下的文件。标"核实"的是我读代码或跑测试确认的；标"未验证"的是云端做不到、要上机确认的。

---

## 1. 结论：slime 能不能"按轮分配信用"？——能，不改 slime

### 1.1 相关数据形状（核实）
| 位置 | 形状 | 依据 |
|---|---|---|
| `Sample.reward` | 每个 Sample 一个 `float` 或 `dict`（`--reward-key` 取标量） | `slime/utils/types.py:131,270-271` |
| `Sample.loss_mask` | `list[int]`，长度 = `response_length`（每个回复 token 一个） | `types.py:132,553-555`（`_validate_response_metadata_lengths`） |
| `Sample.rollout_log_probs` | `list[float]`，长度 = `response_length` | `types.py:134,556-559` |
| 训练数据 `rewards` | 每个 Sample 一个标量（自定义奖励后处理的返回值） | `slime/data/batch_builder.py:263-288` |
| 送到训练端的字段 | **固定白名单**，没有"逐 token 奖励/优势"字段 | `batch_builder.py:464-485` |
| GRPO 优势 | `returns_i = ones_like(kl_i) * rewards_i`：**样本级标量广播到 token** | `slime/backends/megatron_utils/loss.py:784-788`，`slime/utils/ppo_utils.py:533-540` |
| 损失 | 逐 token 使用优势（`advantages` 是 token 级张量） | `loss.py:1160,1237-1243` |
| 损失归约 | 每个 rollout 的 token 平均：分母 `rollout_mask_sums` = 同一 `rollout_id` 所有兄弟样本的 loss_mask 总和；再除以本步 rollout 数 | `batch_builder.py:306-321`，`backends/megatron_utils/cp_utils.py:54-91`，`loss.py:1563-1571` |
| 默认奖励归一化 | 按 `group_index` 分组、按 `rollout_id` 去重；**同一 rollout 的多个片段必须奖励相同，否则报错** | `batch_builder.py:207-252`（229-230 行报错） |
| 自定义奖励后处理 | `--custom-reward-post-process-path`：完全替换上面这段，返回 `(raw_rewards, rewards)`，**每个 Sample 可以不同** | `batch_builder.py:39-41,207-209` |
| 一条轨迹拆成多条样本 | `custom_generate` 可返回 `list[Sample]`，兄弟共享 `rollout_id`；奖励函数对 list 走批量接口；展平前校验 `rollout_id` | `docs/en/get_started/customization.md`（"Returning multiple training samples"）、`slime/rollout/sglang_rollout.py:361-370`、`slime/ray/rollout.py:559-568`、`slime/observability/rollout_data_utils.py:81-106` |
| 按步切分 | `global_batch_size` 数的是 **rollout**，不是样本；同一 rollout 的兄弟样本一定落在同一训练步 | `slime/utils/dp_schedule.py:96-106,126-150` |
| 自定义优势函数 | `--custom-advantage-function-path(args, rollout_data)`，在训练端、**每个 DP rank 只看到本 rank 的样本** | `loss.py:779-782`，`slime/utils/arguments.py:1091-1101` |

结论：slime 没有逐 token 奖励字段，但"每个样本一个标量优势"+"一个 rollout 可以拆成多个样本、损失按 rollout 归约"这两点合起来，就足以实现按轮信用分配。

### 1.2 方案比较
| 方案 | 做法 | 改 slime | 额外开销 | 风险 |
|---|---|---|---|---|
| **S（推荐，已实现）每轮一个样本** | 生成函数把一条轨迹拆成 K 个 Sample（第 k 个：tokens = prompt + 前 k 轮全部内容，response = 第 k 轮模型生成的 token，全部计损失），共享 `rollout_id`/`group_index`；奖励后处理钩子给每个片段各自的优势 A_{i,t}；训练端用 slime 原生 GRPO（标量广播） | 0 行 | 训练端 token 数 = Σ_k(P+e_k) 而不是 P+e_K：按 P=800~1500、每轮生成 150、工具返回 250 估算，2 轮 ×1.7~1.8，3 轮 ×2.3~2.5，6 轮 ×4.0~4.4（**估算，上机实测**）；生成端不变 | 见 1.3 |
| T（备选，已实现 rollout 侧）不拆样本，借道 `teacher_log_probs` | 奖励后处理钩子把逐 token 优势写进 `sample.teacher_log_probs`（slime 会把它原样送到训练端并按 CP 切片：`actor.py:260-273`），`--custom-advantage-function-path` 读回来当优势 | 0 行 | 无 | 挪用字段（与 OPD 冲突；train 端调试转储/指标会把它当 log-prob）；torch 部分**未在云端运行**；只支持 `adv_norm=mean` |
| U 打补丁加字段 | 在 `batch_builder.py` 白名单、`rollout_data_utils.py` dtype 表、`actor.py` CP 切片里加一个 `token_advantages` 字段，再配自定义优势函数 | 约 15~20 行、3 个文件 | 无 | 要维护补丁；**未写** |
| V 自定义损失 `--loss-type custom_loss` | 同样拿不到逐 token 数据，问题同 T/U，没有额外好处 | — | — | — |
| W 只用轨迹标量 | C 的进步量望远镜求和成 R_out + λΦ_K，退化成"带部分分的结果奖励" | 0 | 无 | 不满足 C 的定义 |

推荐 S：只用 slime 文档化的公开接口；每一步都被 CPU 测试用 **slime 的真实代码**（`generate_and_rm_group`、`validate_rollout_id_annotated`、`BatchBuilder.convert`、`build_dp_schedule`）跑通并核对了数值（见第 6 节）。如果上机测得训练端开销不可接受，切到 T（测试里已核对 T 与 S 的逐 token 权重完全相同）。

**三组都用 S**（`sqlrl_segment: true`）：A、B 的优势是轨迹常数，拆分后每个 token 的梯度权重与不拆分完全相同（测试 `test_segmented_equals_unsplit_for_trajectory_level_groups`，误差 <1e-12），这样三组走同一条数据通路、同样的计算量，除奖励外没有别的差别。若想给 A/B 省算力，可单独设 `sqlrl_segment: false`（梯度不变，只是吞吐不同），由决策智能体定。

### 1.3 S 与其他功能的相互作用（核实/未验证分开）
- `--balance-data`：KK 只在一个训练步内部把 micro-batch 分给 DP rank；兄弟片段先被分组进同一步（`dp_schedule.py:126-150`），可以落在不同 micro-batch/rank，分母是整条 rollout 的 `rollout_mask_sums`，所以无影响。**核实**（e2e 测试用真实 `build_dp_schedule`，dp=2，balance-data + dynamic batch）。
- 动态 batch（`--use-dynamic-batch-size`）：片段比整条轨迹短，不会超过 `max_tokens_per_gpu*cp`。**核实**（同上）。
- `global_batch_size`：按 rollout 计数，脚本里设为 `rollout_batch_size*n_samples_per_prompt`（一步一次更新）。**核实**（`dp_schedule.py:96-106`）。
- colocate：只影响生成/训练切换显存，与样本形状无关。**未验证**（需要 GPU）。
- TIS / `--use-tis`：每个片段带自己那一段的 `rollout_log_probs`；训练端在同样的上下文上重算 log-prob，所以对得上。**逻辑核实，数值未验证**。
- 不支持（生成函数里断言报错，不会悄悄出错）：`--partial-rollout`、`--use-score-centering`、`--rollout-top-p<1`（top-p 回放数组没按片段切）、R3 路由回放（稠密模型用不到）。
- 同一批里不能混合 `Sample` 和 `list[Sample]`（`rollout.py:567` 的展平会出错），所以训练模式下生成函数**总是**返回 list（中止时也返回 `[sample]`）。
- slime 自带的 rollout 指标（平均回复长度、平均奖励、截断率）在 S 下是**按片段**统计的；按轨迹的统计由 `rewards.reward_post_process` 每步打日志（`sqlrl batch: acc=… submitted=… mean_turns=…`）。评测（`evaluation=True`）始终返回单个样本，不受影响。

### 1.4 一个需要决策智能体知道的理论事实
设每轮奖励 r_t，轨迹总奖励 R = Σ r_t，轮 t 起的回报 G_t = Σ_{k≥t} r_k。策略梯度里 E[∇log π(a_t|s_t)·(R − G_t)] = E[∇log π(a_t|s_t)·Σ_{k<t} r_k] = 0（过去的奖励由 s_t 决定），所以**按轮信用分配不改变梯度期望，只降低方差**（REINFORCE 的 reward-to-go）。对 C（γ=1）：G_t = R_out + λ(Φ_K − Φ_{t−1})，标量版 R = R_out + λΦ_K，两者只差一个只依赖历史的基线 λΦ_{t−1}。因此：
- C 与"标量版 C（带部分分的结果奖励，W）"的目标函数相同，差别在方差（以及 GRPO 组归一化、PPO 截断这些非线性带来的小差异）。如果要把"按轮信用分配本身的作用"和"部分分奖励的作用"分开，需要再加一组 C-scalar（`sqlrl_segment:false, sqlrl_allow_scalar_c:true` 已支持）。
- 如果 γ<1，目标函数才真正改变（偏好更早取得进展）。默认 γ=1。
- B 与 C 的本质区别在于 B 是"每轮都发奖励再求和"，重复执行同一个好查询可以刷分（最多 N 次）；C 望远镜求和后刷不了。

---

## 2. 接口

### 2.1 数据（与数据智能体 `prep_spider.py` 的输出一致）
jsonl，每行 `{"id", "prompt": 问题文本, "label": 标准 SQL, "metadata": {...}}`；用到的 metadata：`db_path`（绝对路径，优先）、`db_id`（配合 `sqlrl_db_root` 兜底）、`db_relpath`、`question`、`gold_sql`、`schema_ddl`（有就直接放进提示，与 `sql_env.get_schema` 格式相同；没有就现读库）。**不要**传 `--apply-chat-template`：提示由生成函数自己用 tokenizer 的聊天模板渲染（含工具定义）。

### 2.2 slime 参数（`run_sql_rl.sh` 已写好）
```
--custom-generate-function-path    generate_sql.generate
--custom-rm-path                   rewards.reward_sql
--custom-reward-post-process-path  rewards.reward_post_process
--custom-config-path               <run_dir>/sqlrl_config.yaml   # sqlrl_* 键，slime 原样挂到 args 上（arguments.py:2212-2218）
--reward-key score  --eval-reward-key correct  --advantage-estimator grpo
PYTHONPATH 含 sqlrl 目录
```
钩子签名（与 slime 契约一致，测试里核对）：`async generate(args, sample, sampling_params, evaluation=False) -> Sample | list[Sample]`；`async reward_sql(args, sample | list[Sample]) -> dict | list[dict]`；`reward_post_process(args, samples) -> (raw_rewards, advantages)`。

### 2.3 每条轨迹记录（`sample.metadata["sqlrl"]`）
`db_path, prompt_len, submitted_sql, status, summary{n_turns, submitted, n_tool_calls, n_tool_errors, final_action}`，以及 `turns[k] = {turn, action ∈ execute|submit|submit_text|invalid_call|text|truncated, sql, exec_ok, error, error_type, n_rows, result_truncated, finish_reason, n_tool_calls, span=[s,e)（该轮模型 token 在 response 里的区间）, n_gen_tokens, n_obs_tokens, exec_s}`。片段另有 `metadata["sqlrl_segment"] = {turn, n_turns}`。
奖励 dict：`score`（轨迹标量 R）、`returns`（各轮 G_t）、`turn_rewards`、`phi`、`phi_final`、`outcome`、`correct`、`submitted`、`exec_ok_rate`、`n_turns`、`turn`、`group`（以及标准答案执行失败时的 `gold_error`，此时该样本 `remove_sample=True`）。

### 2.4 Token 序列与 loss mask（核实，`tests/test_generate.py`）
- 每轮把 `prompt_ids + 已有 response` 的 token id 直接发给 SGLang `/generate`（不重新渲染、不重新分词，避免分词漂移）；模型输出 token 计损失，logprob 用 SGLang 返回值。
- 工具返回拼接：模型自己的 `<|im_end|>` 之后追加 `"\n<|im_start|>user\n<tool_response>\n{结果}\n</tool_response><|im_end|>\n<|im_start|>assistant\n"`（多个调用就多个 `<tool_response>`），loss_mask=0、logprob=0。如果模型不是以 `<|im_end|>` 结束（比如 `<|endoftext|>`），补一个不计损失的 `<|im_end|>`。
- 测试核对：整条轨迹解码后与 Qwen3 模板渲染整段对话**逐字节相同**；mask=1 的 token 解码后正好是各轮模型输出；logprob 与 mask 对齐。
- 每轮生成上限 `min(sqlrl_max_tokens_per_turn, 剩余上下文, 剩余回复预算)`；工具输出超出上下文则截断并标 TRUNCATED（同 ReTool 例子）。

---

## 3. 轮次协议、提交方式、轮数上限

- **工具**（Qwen3 原生格式，JSON 在 `<tool_call>…</tool_call>` 里）：`execute_sql(sql)` 返回结果文本；`submit_sql(sql)` 提交并结束。
- **提交方式选专门的 `submit_sql` 工具**，不用"最终消息里的 sql 代码块"。理由：与执行工具同一种格式，解析无歧义；"探索"和"作答"在动作上分开，奖励不用猜哪个代码块是答案；模型写在思考里的 SQL 不会被误判为提交。没有工具调用的纯文本回复 = 未提交（可用 `sqlrl_allow_text_submit: true` 打开"最后一个 ```sql 块算提交"的兜底，默认关；基线评测时可两种都报以衡量格式问题）。
- 每轮只执行**第一个**工具调用，其余调用各返回一条错误；格式错误/未知工具返回错误文本，轨迹继续（算一轮）。
- **最多 N=6 轮**（一轮 = 一次模型生成），沿用 ARL_BRIEF 的建议。只剩最后一轮时，工具返回末尾附提醒 "this is your last turn. Call submit_sql…"（三组相同）。第 N 轮仍未提交 = 未提交。**N 要上机定**：用 `eval_sql.py` 跑基线，看轮数直方图（summary 里的 `turn_histogram`）和未提交率；若基线 >5% 的轨迹用满 6 轮且最后才提交，考虑放到 8。
- 给模型看的结果：列名 + 总行数 + 前 30 行，总长 ≤2000 字符，单元格 ≤100 字符，截断处有明确标记；错误信息原样（≤500 字符）。**只返回模型自己查询的结果**，标准答案不出现在任何工具返回里。

---

## 4. SQL 工具环境（`sql_env.py`，核实）
只读五重保护：`file:…?mode=ro` URI；`PRAGMA query_only=ON`；authorizer 只放行 SELECT/READ/FUNCTION/RECURSIVE（拒绝 PRAGMA、ATTACH/DETACH、所有写和 DDL、事务、VACUUM 等）；`SQLITE_LIMIT_ATTACHED=0`；首个关键字必须是 SELECT/WITH/VALUES（跳过注释和括号）。Python sqlite3 自身拒绝多语句。墙钟超时 5 s（progress handler，每 10 万条 VM 指令检查一次（上机实测精度 1.001 s），覆盖执行与取数）；打分用的行数上限 100 000（与 SPIDER_EVAL_SPEC 一致，超过即 `truncated`，判为不一致、Φ=0），字符上限 2 千万；SQL 长度上限 8000 字符。每次查询新开连接，在 16 线程的线程池里跑（上机实测：线程池不提高吞吐——GIL；作用是让慢查询/超时不阻塞其他轨迹），`execute_async` 供 asyncio 并发调用；进程内 LRU 缓存（按库+SQL），奖励函数复用生成时已执行的结果，不重复执行。
与 SPIDER_EVAL_SPEC 的差别：规范允许少数只读 PRAGMA（table_info 等），我们的工具一律拒绝 PRAGMA（schema 已在提示里；标准答案都是 SELECT，不影响判分）。

---

## 5. 奖励（`rewards.py`）——精确定义与默认系数

记 K = 轨迹的轮数，t = 1..K。

**结果一致 `results_equal`**：= SPIDER_EVAL_SPEC v1 的 canonical 模式（数据智能体规定 RL 奖励用这个）：两边都空即一致；行数、列数不同即不一致；允许列置换；标准 SQL 匹配 `\border\s+by\b` 时比较行序，否则按多重集合；单元格规范化（整数值浮点转 int、其他浮点保留 10 位有效数字、bool→int、NaN/Inf/BLOB 转标记，字符串原样）；预测超过行数上限即不一致。实现见 `result_match.py`，与数据智能体的 `spider_exec.result_eq(mode="canonical")` 在 4000 组随机结果上逐一比对全部相同（`tests/test_spec_alignment.py`）。可通过 `sqlrl_results_equal_path: spec_adapter.results_equal` 直接改用他的实现。

**部分重合度 Φ（`partial_match`，"列匹配后的按行多重集 F1"）**，在规范化后的单元格上计算：
1. 预测不可执行，或预测超过行数上限 → 0
2. 两边都空 → 1；恰好一边空 → 0
3. `results_equal(pred, gold, order_matters=False)` → 1（Φ 不看行序）
4. 列对齐：sim(j,k) = 标准第 j 列与预测第 k 列取值的多重集 F1；求一一匹配使 Σsim 最大（预测列 ≤12 用精确的状态压缩 DP，否则贪心），保留 sim>0 的对；c = 保留对数（c=0 → 0）；col_F1 = 2c/(m+n)（m、n 为标准、预测的列数）
5. 把标准行投影到匹配上的标准列、预测行投影到对应的预测列（同一顺序），row_F1 = 两个投影行多重集的 F1
6. Φ = col_F1 × row_F1 ∈ [0,1]；**Φ=1 当且仅当不计行序时结果一致**（随机测试 300 例核对）
例：标准 (name, age) 3 行；只查 name 且 3 行都对 → 2/3；查全部 6 个歌手的 (name, age) → 2/3；`SELECT *`（4 列，3 行对）→ 2/3；重复行 [1,1,2] vs [1,2] → 0.8。

**结果奖励 R_out**（A/B/C 共用）：提交且一致 → `r_correct=1.0`；提交但不一致或执行失败 → `r_wrong=0.0`；未提交（纯文本、截断、用满轮数、只有格式错误的调用）→ `r_nosubmit=-0.1`。
未提交给小负分是为了不让"不作答"与"答错"同分；量级 0.1 远小于答对的 1，不会让模型为避免负分而乱交。

**Φ_t**：第 t 轮发出了查询（execute 或 submit）且可执行 → Φ(该轮结果, 标准结果)；否则（报错、格式错误、纯文本）→ 0（`c_phi_on_error: zero`，默认，按 BRIEF 字面"第 t 轮查询结果的重合度"）或 Φ_{t−1}（`hold`）。Φ_0=0。

**A**：R = R_out；所有轮 G_t = R。
**B**：R = R_out + Σ_{发出查询的轮} [b_exec·1(可执行) + b_phi·Φ_t]，`b_exec=0.02`，`b_phi=0.045`；所有轮 G_t = R（轨迹内求和成标量，BRIEF 原意）。
**C**：r_t = λ(Φ_t − Φ_{t−1})，r_K 再加 R_out；G_t = Σ_{k≥t} γ^{k−t} r_k，`λ=c_lambda=0.4`，`γ=c_gamma=1.0`；R = G_1。γ=1 时 G_t = R_out + λ(Φ_K − Φ_{t−1})。

**系数的量级理由**：
- 过程奖励总量上限 ρ=0.4 × 结果奖励差（1.0）：B 最多 N(b_exec+b_phi) = 6×0.065 = 0.39；C 的过程部分 = λΦ_K ≤ 0.4。
- 由此"任何答对的轨迹 > 任何答错的轨迹"：B 中答错最多 0 + 0.39 < 1；C 中答对时 Φ_K=1，R = 1.4，答错 R < 0.4（`test_reward_bounds_success_dominates`）。
- B 和 C 的过程奖励上限相同（0.39 vs 0.40），两组比较的是"怎么发"，不是"发多少"。B 的 b_phi 比 b_exec 大，使过程奖励主要来自"离答案多近"，而不只是"能跑"。
- 0.4 这个比例是判断：再大，过程奖励会压过结果信号（尤其 B 可刷分）；再小，三组差别可能淹没在噪声里。

**优势（三组用同一规则，`reward_post_process`，在整批 rollout 上算）**：组 g = 同一题的 n 条轨迹；μ_g = 组内各轨迹 R 的均值，σ_g = 无偏标准差。片段（第 t 轮）的优势
- `adv_norm: mean`（默认）：A_{i,t} = G_{i,t} − μ_g（Dr.GRPO 式只减均值，= slime 加 `--disable-grpo-std-normalization`）
- `adv_norm: std`：A_{i,t} = (G_{i,t} − μ_g)/(max(σ_g, std_floor) + 1e-6)，`std_floor=0.1`；`std_floor=0` 时 A/B 与 slime 默认 GRPO 完全相同（测试核对，误差 <1e-9）
默认选 mean 的理由：① 上面"过程奖励 ≤ 0.4×结果"的量级约束只有在不除以 σ 时才成立——除以组内 σ 会把 B 在"全组都答错"时的微小过程差异放大成 ±1 的优势；② C 在"全组都答对且 R 相同"（σ=0）时，后面几轮的 G_t ≠ G_1，除以 σ 会爆掉（std 模式靠 std_floor 兜底）。代价：优势量级约为 std 模式的一半，相当于学习率减半（要不要把 lr 从 1e-6 调到 2e-6 由决策智能体定）。
基线选择：所有轮都用组内轨迹回报的均值 μ_g（第 1 轮的优势与标准 GRPO 完全一致）。这是合法基线（不依赖当前轮动作），但对后面的轮次不是最优基线（理想的是 V(s_t)）；按"轮序号"分组求基线在组内后几轮样本很少时会把唯一样本的优势置 0，故不采用。

---

## 6. 测试（`python3 -m pytest -q tests`，云端 Python 3.13，94 个全部通过）
| 文件 | 内容 |
|---|---|
| `test_sql_env.py`（34） | 16 种写/管理语句、3 种多语句全部拒绝且库文件哈希不变；递归 CTE 死循环与三表笛卡尔积在 0.5 s 被中断；2 万行结果的行数/字符上限与展示截断；错误原样+截断；只读打开不产生 journal 文件；300 个并发查询（含 6 个超时）正确且超时并行；缓存命中 |
| `test_result_match.py`（12） | 列置换、ORDER BY、缺列/多行/多列/重复行的 Φ 手算值、空结果各种情形、截断、1 vs 1.0、Φ∈[0,1] 且 Φ=1⇔一致 |
| `test_spec_alignment.py`（4） | 与数据智能体 `spider_exec` 的 `result_eq(canonical)`、`norm_cell`、ORDER BY 规则逐一比对 |
| `test_generate.py`（14） | 多轮轨迹与模板渲染逐字节一致、loss mask/logprob 对齐、片段切分不变量、轮数上限与最后一轮提醒、纯文本不算提交、文本兜底、多个调用只执行第一个、格式错误继续、长度截断、中止、缺 `<|im_end|>` 时补齐、评测模式返回单样本、上下文预算、重试清状态、签名 |
| `test_rewards.py`（17） | A/B/C 手算数值（C：r=[0.2,−0.2,0.32,1.08]，G=[1.4,1.2,1.4,1.08]，验证望远镜恒等式；hold 策略；γ=0.5）；C 的逐片段优势 [0.75,0.55,0.75,0.43,−0.75]；A/B 在 std/mean 两种模式下与 slime 默认 GRPO 一致（拆分与不拆分各测）；std_floor 防爆；在真实小库上跑 `reward_sql`（Φ=[2/3,2/3,1]，G=[1.4,1.133,1.133]）；标准答案执行失败 → remove_sample；ORDER BY 题顺序错误 → 不一致但 Φ=1 |
| `test_e2e_fake.py`（7） | 用 **slime 真实的** `generate_and_rm_group`（按路径加载我们的生成与奖励钩子）→ `validate_rollout_id_annotated` + 展平 → `BatchBuilder.convert`（调用我们的后处理钩子）→ `build_dp_schedule`（dp=2、balance-data、动态 batch）：每个片段恰好训练一次、兄弟片段同一步、`rollout_mask_sums` 正确、每个 token 的梯度权重 = −A_{i,t}/轨迹 token 数/rollout 数；A/B 拆分与不拆分逐 token 相同；C 按轮与标量版不同；备选方案 T 与 S 逐 token 相同 |
| `test_eval.py`（2） | 假 OpenAI 兼容服务（completions 与 chat 两种接口）上跑 `eval_sql.py`，核对准确率 0.5、平均轮数 1.5、工具报错率 0.2、未提交率 0.25 |
| `test_check_template.py`、`test_run_script.py`（4） | 上机检查脚本自身逻辑；启动脚本三组的命令行完全相同、YAML 只差 `sqlrl_group`、YAML 与代码默认值一致、脚本里没有 `pkill -9`/`ray stop`/wandb |

云端用的替身（只在缺包时装上）：最小 torch/httpx/ray 桩（只为能 import slime 真实的 `Sample` 和批处理代码，测试路径不做张量运算）、字符级假分词器（带 Qwen 特殊 token id）、按脚本返回工具调用的假 SGLang。**torch 代码（`alt_token_channel.token_channel_advantages`）未在云端运行**；S 方案在训练端不需要任何自定义 torch 代码。

---

## 7. 上机核对清单
1. `python check_template.py --model <Qwen3-4B-Instruct-2507>`：我的 `render_qwen3` 与真实聊天模板逐字节相同（系统+工具、带/不带正文的工具调用、连续工具消息）；特殊 token 都是单 token；增量分词 = 整段分词。不一致时以真实模板为准，改 `prompting.tool_response_suffix`。
2. 同一脚本加 `--sglang-url`：SGLang 的 `output_token_logprobs` 在 finish=stop 时是否**包含** `<|im_end|>`。包含 → 模型的停止决策被训练（期望）；不包含 → 当前代码会补一个**不计损失**的 `<|im_end|>`，停止决策不被训练，需要改成计损失（logprob 要另取）——报告决策智能体。
3. `<tool_call>` 在 tokenizer 里是否 special；`--rollout-skip-special-tokens` 与我们无关（我们自己 decode token id），但 eval 的 completions 接口要确认 `<tool_call>` 出现在返回文本里（已传 `skip_special_tokens: false`）。chat 接口需要 SGLang 用 `--tool-call-parser qwen25` 启动。
4. 数据：`prep_spider.py` 输出的 `metadata.db_path` 在机器上存在；`gold_is_empty` 的题对奖励有漏洞（任何空结果都算对，Φ 也是 1）——建议训练用 `train_nonempty.jsonl`，由决策智能体定。
5. 吞吐：同一配置分别跑 `sqlrl_segment: true/false`（A 组，几步），记录每步生成时间、训练时间、训练 token 数，决定 S 还是 T。
6. 轮数 N：基线评测的 `turn_histogram` 与未提交率（第 3 节）。
7. 显存/并行：4B、96 GB 卡，脚本默认 TP=1、CP=1、`max_tokens_per_gpu=16384`、CPU 卸载 Adam、colocate、`sglang_mem_fraction_static=0.6`——都是起点，训练智能体按实测调。
8. 进程清理：脚本用 `setsid` 起自己的 Ray（独立端口 26379/28265、独立临时目录），退出时只 `pkill -s <本会话>`。确认退出后 `ps -eo pid,sid,cmd | grep -E "ray|sglang"` 没有残留，且 JupyterLab 不受影响。若 SGLang 子进程自己 `setsid` 逃出会话，需要补按命令行（含本 run 的临时目录/端口）的清理。
9. `--eval-temperature 0` 在 slime 的评测路径下是否真是贪心（SGLang 对 temperature=0 的处理）。
10. 状态文件 `$ARL/state/train_<run>.status`（running / completed / failed:<code>）与环境智能体的看门狗约定对齐。

## 8. 我最不确定的地方
- SGLang 是否在 `output_token_logprobs` 里返回停止 token（第 7 节第 2 条）——影响"何时停"是否被训练。
- S 方案的训练端开销（估算 ×1.7~4，取决于轮数分布和 schema 长度），以及它对单步耗时的实际占比（colocate 下生成可能才是大头）。
- `adv_norm=mean` 与 slime 常见配方（std 归一化）的学习率匹配问题。
- Φ 的定义是我提出的版本；与 BRIEF 的直觉一致，但"列 F1 × 行 F1"对"多查了几列"的惩罚（例：`SELECT *` 得 2/3）是否合适，需要决策智能体拍板。
