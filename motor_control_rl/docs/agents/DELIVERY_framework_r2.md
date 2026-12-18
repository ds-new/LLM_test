# v6.2 第二轮交付说明：框架侧（模型框架智能体，2026-12-17 19:16）

依据：`SPEC_V62_R2.md` §4、`plan_review/REVIEW_V62.md`（M8、链路检查的检出力、"还没审完的"）、决策智能体 17:31 / 17:51 / 17:48 / 18:27 / 18:43 / 19:00 的六条消息。
工作树 `/tmp/bv62`。全部在云端、CPU、测试密钥下完成；没有连服务器、没有用 GPU、没有读 `tasks/hidden/`，没有读任何题目的 hidden 字段
（新脚本只取任务的 `public`，用例里用"碰 hidden 即报错"的替身验证）。预注册没有动（不是我的文件），**没有改任何判据数值**。

## 0 一览

| # | 任务 | 结果 |
|---|---|---|
| 1 | M8：断言并记录训练 rollout 的采样参数 | 完成。v6 下 launch 启动前断言，`run_config.json` 写 `rollout_sampling` / `val_temperature`；v5 逐字不变 |
| 1b | 只读事实核对脚本（不进包） | 完成。只凭落盘做不了（脚本如实报告，退出码 4）；另给了"用模型重算"的可行做法，小模型上能把截断与不截断分开 |
| 2 | 复核 `diagnostic_copy` | 与我的用例无冲突；补了两处口子（旧密钥/短密钥按形态抹、任何层的 `served.jsonl` 都不带回），你的用例原样通过 |
| 3 | 文档与预算表改成运行时 LoRA 的说法 | 完成：`disk.py`、`smoke.py`、`sync_check.py`、`run_all.sh`（注释）、`README_AUTODL.md`（新增"v6.2 修订"12 小节）、`AUTODL_CHECKLIST.md`（新增 §12） |
| 4 | P1 工具 | 完成：`rl/autodl/chain_prompts.py`（9 条拉丁方，打印 sha256）+ 清单 §12.2（A / A′ / B1 / B2 四种情形） |
| 5 | `check.json` 的验收字段 | 原有键都在、不改名；新增 `reference_sha256`、`kind`、`version` 与只报告的对照量 |
| 6 | 自查 launch / run_state 的续跑与步数路径 | 完成。路径正确；发现并修掉一处口子（已完成的运行目录不核对步数）；发现一条会让 N1 失败的旧文档建议，已改 |
| 7 | （17:51 新增）`history.jsonl` | 完成：每次检查追加一行，14 个键 |
| 8 | （17:51 新增）G1 无人工放行的文档改写 | 完成；另让 `run_all.sh` 在 v6 下提前拒绝 `R2_PILOT_ACCEPTED` |
| 9 | （18:27 新增）训练中断的处置与披露 | 完成：文档按裁决原文写入；`launches.jsonl` 补了中断信息与汇总命令；账本保留情况已用用例确认 |
| 10 | （18:43 新增）按 `PREPILOT_USAGE.md` 补全 P2/P3 与 rejudge 的步骤 | 完成（文件 18:46 出现后据它写的）：README「v6.2 修订」§7、§8，清单 §12.3、§12.5 |
| 11 | （19:00 新增）v6.2 正式训练必须 `R2_KEEP_CKPTS=2` | 完成：launch 与 pipeline 拒绝、磁盘预检按两份检查点算、文档改写；单个运行峰值见 §5b |

**最终全量（19:04–19:07）：`836 passed, 23 skipped`，全绿。** 此前几轮里出现过的失败都在别人名下的文件里、当时正在被改（逐次归因见 §9）。

## 1 M8：训练侧采样参数

### 1.1 verl 0.6.1 里这些参数怎么起作用（读源码，`/home/claude/work/verl_src/full061`）
- 键名：`actor_rollout_ref.rollout.{temperature, top_p, top_k, n}`，验证是 `actor_rollout_ref.rollout.val_kwargs.{temperature, do_sample, …}`。
  缺省值（`verl/trainer/config/rollout/rollout.yaml:10-17,99-102,123-142`）：temperature 1.0、top_k −1、top_p 1、n 1；验证 temperature 0、do_sample False。
- 训练 rollout：`vllm_rollout_spmd.py:255-270` 把 rollout 配置里名字同时是 vLLM `SamplingParams` 属性的键（temperature / top_k / top_p / n / ignore_eos）
  传给 `SamplingParams`，n 随后固定为 1（每题 8 个回答靠 `ray_trainer.py:1032` 的 repeat，取 `rollout.n`）。训练批的 meta_info 不带 `do_sample`
  （只有验证 `:575` 与 REMAX 基线 `:1053` 会设），所以 `rollout.do_sample` 在 vLLM 路径里不起作用。`SamplingParams` 直接交给 `LLM.generate`，
  模型目录 `generation_config.json` 的缺省采样参数不经过这一层。
- 验证：`do_sample=false` 时 `vllm_rollout_spmd.py:354-361` 强制 temperature 0、top_p 1.0、top_k −1、n 1；`do_sample=true` 才用 `val_kwargs.temperature`，
  且 `verl/utils/config.py:192` 要求那时 temperature > 0。所以"验证温度 0"要同时看 `do_sample=false`。

### 1.2 改了什么
- `rl/autodl/config_check.py`：`ROLLOUT_SAMPLING` / `VAL_TEMPERATURE`（= `rl.v6.settings` 的登记值，有绑定用例）、`sampling_problems(cfg)`（逐项比较，
  缺键、布尔、字符串、非整数的 top_k/n 都算问题）、`sampling_facts(cfg)`（只取值）、`check_resolved(cfg, table, sampling=False)`（`sampling=True` 时
  追加 M8 的问题，文字以 `不变量失败：M8` 开头）；`probe_keys()` 在 v6 下另查这 6 个键存在并打印缺省值。
- `rl/autodl/launch.py`：`main()` 在 `R2_TASKSET=v6` 时以 `sampling=True` 调用（`--check` 模式同样断言）；`run_config(table, args, env, resolved=None)`
  在 v6 下把 `sampling_facts(resolved)` 并入返回值（v6 而不给 `resolved` 即报错）。
- `run_config.json` 的形状（恰好如此，已用验收端的 `settings.check_run_sampling` 验过）：
  `"rollout_sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "n": 8}, "val_temperature": 0`。值取自解析后的配置（事实），不是常数。

### 1.3 自行决定的细节
- **只断言、不覆盖**：没有往 verl 命令行加 temperature / top_p / top_k 的覆盖项。理由：规格写的是"断言"；加覆盖会改 `overrides`（验收端 R23 在核对它），
  而且我没有真实 verl 可以试新覆盖项。代价：缺省值若被人改了，launch 会拒绝启动而不是自动纠正——这正是想要的。
- "验证为 temperature 0"实现成两条：`val_kwargs.temperature == 0` **且** `val_kwargs.do_sample is False`（1.1 的理由）。
- `n` 必须是 8 对 v6 的所有训练启动都生效，包括冒烟（冒烟本来就是 32×8）。v6 下设 `R2_N=4` 会在启动前被拒。
- v5 不看这些键、不写这两个字段（见 §7 的差分）。
- 旧的 v6.1 运行目录（`run_config.json` 没有这两项）不能用 v6.2 代码续跑——本来 `rl_v6_sources` 哈希变了也续不了。

### 1.4 用真实配置核对（云端能做到的程度）
云端没有 hydra / verl，跑不了 `--cfg job --resolve`。替代：用 verl 0.6.1 源码里那份完整的缺省配置
`verl/trainer/config/_generated_ppo_trainer.yaml` + `launch.values()` 的 58 个覆盖值拼出解析结果，结果：
```
生成的整份配置里的缺省值: {'temperature': 1.0, 'top_k': -1, 'top_p': 1, 'do_sample': True, 'n': 1, 'ignore_eos': False}
  val_kwargs {'top_k': -1, 'top_p': 1.0, 'temperature': 0, 'n': 1, 'do_sample': False}
sampling_problems: []
sampling_facts: {"rollout_sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "n": 8}, "val_temperature": 0}
check_resolved(sampling=True): True      验收端 check_run_sampling: []      58 个覆盖键全部存在于真实缺省配置: True
```
真实 `--resolve` 的核对留给服务器：`rl/tests/test_v6_2_launch.py::test_m8_real_verl_resolved_config`（云端跳过）与 `run_all.sh check`。

### 1.5 只读事实核对脚本（不进包）
`/home/claude/work/agents/framework/rollout_truncation_check.py`（+ `test_rollout_truncation_check.py`）。
- **只凭落盘：做不了。** verl 0.6.1 的落盘（`ray_trainer.py:428-486`）每行只有 `input` / `output`（`skip_special_tokens=True` 解码后的文本）/ `gts` / `score` / `step`
  与奖励附带字段，没有 token id，更没有逐 token 概率。批里的 `rollout_log_probs` 只有被采到的那个 token 的对数概率，而 vLLM 0.11.0 缺省
  `logprobs_mode="raw_logprobs"`，取自温度与截断之前的原始 logits（查了 vLLM v0.11.0 文档页上的 `vllm/v1/sample/sampler.py` 源码），所以它和
  `training/rollout_probs_diff_*` 指标也看不出有没有截断。脚本对这种落盘打印原因并以退出码 4 结束。
- **可行的替代（我加的，不在规格里）**：`--model <起点模型>`，把"提示 + 落盘回答"做教师强制前向，得到每个位置的完整分布，统计落盘回答的 token 落在
  截断集合（先 top-k 20、再在其内按重新归一化的概率做 top-p 0.8——对照了 vLLM **v0.11.1** 文档页上 `apply_top_k_top_p` 的源码：top-k 之外置 −inf，
  对剩下的做 softmax，升序累计概率 ≤ 1 − p 的去掉、最大的总是保留；v0.11.0 的同一页没有查到，用的是相邻补丁版本。脚本另按字面口径各报一个数：
  名次 > 20、累计概率 ≥ 0.8）之外的个数，并与"不截断采样时的期望"（各位置集合外概率质量之和）比较。
  第 1 步的 rollout 在任何更新之前采样，策略就是起点模型，不需要 adapter。提示由 `gts` 经 `rl.autodl.sync_check.prompt_builder` 重建
  （落盘的 `input` 丢了对话模板标记）。结论四种：untruncated（退出码 0）/ truncated 或 neither（3）/ 信息量不够（5）。
- 小模型上的结果（同一个随机初始化的 2 层 Qwen3，分别按不截断与截断采样 480 个位置）：
  ```
  不截断采样  observed_outside_set 394   期望 382.48 ± 8.81   verdict untruncated
  截断采样    observed_outside_set   0   期望 383.38 ± 8.78   verdict truncated
  ```
- 局限（写在脚本说明与报告里）：落盘是文本，重新分词是规范切分，个别位置可能与当时采到的 token 切分不同；重算的数值精度与采样时不同，边界上的 token
  可能被算到另一边；回答末尾的结束符没有落盘。三者只影响个位数。小模型用例特意用词级分词器，避开第一条——真实 BPE 文本上这一条有多大没有数据。
- 用法见 `AUTODL_CHECKLIST.md` §12.6。脚本需由决策智能体单独上传；`--model` 模式要在 trusted 根目录、带该运行训练时的环境运行。

## 2 链路保真检查：证据、历史、对照、P1

### 2.1 `check.json`（验收端读）
原有的键全部保留、含义不变。本轮新增：`kind='r2-chain-check'`、`version=2`、`reference_sha256`（`reference.json` 文件字节的摘要，把两份文件绑在一起）、
`base_reference`、`adapter_effect`（只报告，见 2.3；没做对照时为 null）。`min_rate` 是字符串，原样保存传入的写法；`adapter_sha256` 只测基座时为 null。
`chain_check.evidence_problems(check, reference, reference_sha256=…, min_rate=…, prompts_sha256=…, adapter_sha256=…, base_sha256=…)`
是给验收端备的纯函数（只凭两份 JSON 重算判定并比对登记值，返回问题列表）；验收端已自己写了 `collect.check_chain_evidence`，我读过，与实现一致。

### 2.2 `history.jsonl`
- 路径 `chain-check/<评测目录名>/history.jsonl`，只追加。每行恰好 14 个键（`chain_check.HISTORY_KEYS`）：
  `time, stage, passed, positions, agree, rate, min_rate, prompts_sha256, adapter_sha256, base_sha256, served_sha256, reference_sha256, exit_code, message`。
- `check` 每次运行记一行：达标（`passed=true`，`exit_code` 0）、不达标（`false`，3）、输入不自洽（`null`，2——这种没有判定，`check.json` 不写）。
  命令行缺省路径 = `--out` 同目录；pipeline 显式传 `--history`。先记历史、再写 `check.json`。
- `collect` / `reference` 子进程自己失败时由 `pipeline.chain_check()` 记一行：`stage` 为 `collect` / `reference`，`passed=null`，`exit_code` = 子进程退出码，
  带上 `min_rate`、登记的提示摘要、adapter 与基座摘要。
- 提醒验收端一处口径：它的 `below = sum(passed is not True)` 会把 `exit_code=2` 的行也算成"不达标"，想分开披露就按 `exit_code` 分。

### 2.3 与"只有起点模型"的对照（回应计划审查关于检出力的意见；只报告，不改判据）
`reference --contrast-base`：同一个已载入的参考模型、同一批输入，再做一次 peft `disable_adapter()` 的前向，得到只有起点模型时的首选 token。报告
- `base_reference = {positions, agree, rate}`：同一份服务端输出对"只有起点模型"的参考的一致率——就是反向对照（服务挂、参考不挂）；
- `adapter_effect = {positions, served_adapter, served_base, served_neither, rate}`：两份参考首选不同的位置上，服务端输出与谁相同。
`warnings` 里两种提示：两份参考处处相同（这份提示没有分辨力）；服务端在这些位置上更多地与起点模型相同（很可能没用上 adapter）。
pipeline 对带 adapter 的检查缺省打开（`R2_CHAIN_CHECK_CONTRAST`，空/1 做，0 不做）。判定仍只看总一致率。
是否把 `adapter_effect` 纳入判定属于改条文，**待用户确认**；P1 会把两种口径的数都量出来。
云端验证：小模型上 `disable_adapter` 的首选 token 与另起一个只有基座的参考模型逐位置相同（`test_reference_contrast_forward_equals_a_base_only_reference`，peft 0.17.1）。

### 2.4 P1 的工具与清单
- `python -m rl.autodl.chain_prompts --out <文件> [--tokenizer <模型目录>]`：缺省 = 登记用的那一份。取题按 17:48 的确认：
  `tasks.training_refs(400, 2)` 的训练引用里每格第 0 号预留题，难度 1/3/5，三族 9 道；变体 `['hi','lo','mf'][(f + d) % 3]`；行序先族后难度；
  id 形如 `F-TUN-d1-i0-hi`；每行另带 `family / difficulty / index / variant`（`chain_check` 只读 `id` 与 `messages`）。只读训练缓存（缺题报 `CacheMiss`，
  不现场出题）、只取 `public`。末尾打印 sha256、每条的字符数与提示 token 数（有分词器时）。`--variants hi|lo|mf|all`、`--index 0..9`、`--difficulties`
  可另出别的版本（打印"不是登记用的那一份"）；同一路径内容不同则拒绝覆盖；`--index ≥ 10` 拒绝（不是预留题）。
  预留题的定义与评测智能体的 `rl/v6/prepilot.py`（每格前 10 道）一致。
- `AUTODL_CHECKLIST.md` §12.2：A（服务挂/参考挂）、A′（服务挂/参考不挂）、B1（都不挂，底噪）、B2（服务不挂/参考挂）的命令、预期、读法、
  重复性、用拟定下限各判一次、交回什么、失败处理。A′ 由 A 的对照前向直接给出，B1/B2 共用一次 collect。
- 用小模型 + 替身服务端把四种情形的命令行实际走了一遍（证据在 `/tmp/fw_scratch/p1demo/`）：
  ```
  A   360/360 一致；对"只有基座"的参考 68/360；两份参考首选不同的 292 个位置上 与带 adapter 的相同 292、与基座的相同 0   → check 退出码 0
  B1  360/360 一致
  B2  105/360 一致；对"只有基座"的参考 360/360；首选不同的 255 个位置上 与带 adapter 的相同 0、与基座的相同 255        → check 退出码 3，warnings 点名
  ```
  小模型的 adapter 改变了大部分首选 token，真实的 50 步 RL adapter 不会这样——这正是 P1 要量的。

## 3 `diagnostic_copy` 复核
- 与我的用例没有冲突（我的用例原先不碰它）。你 17:20 的改动本身没问题。
- 两处口子，已在 `pipeline.py`（我名下）补上，你的用例 `test_v62_diagnostic_copy_redacts_serve_key_and_skips_served_tokens` 原样通过：
  1. 只按"当前环境里的密钥原文"替换时，**换过密钥之前留下的旧服务日志**、以及**短于 8 个字符的密钥**不会被抹。新增 `redact_secrets()`：
     在原文替换之外再按形态抹——`api_key` 字段的取值（`'api_key': 'x'`、`api_key=['x']`、`OPENAI_API_KEY=x`）、`--api-key x`、`Bearer x`。
     字段名后必须紧跟 `:` 或 `=`（`api_key_fingerprint` 这类不动）。环境里没有 `OPENAI_API_KEY` 时仍照常复制（你的用例如此要求；
     流水线里起服务与评测都要求它非空，所以正式使用时总是处理的）。
  2. `served.jsonl` 原先只在路径含 `chain-check` 时跳过；手工做 P1 时输出目录不一定叫这个名字。现在任何位置的 `served.jsonl` 都不带回。
- `history.jsonl`、`check.json`、`reference.json` 照常带回（有用例）。

## 4 launch / run_state 的续跑与步数路径（自查）

### 4.1 读码结论：路径正确
- 保存时机：`save_freq=50` → 第 50、100、150 步保存（最后一步无论如何都保存）；`test_freq=25` → 每个保存步都先验证再保存，所以检查点落盘时
  账本尾部已封印，`finalize` 状态的判据（尾部是 seal 且最后训练步 = 检查点步）成立。
- `adapters/step_N`：每次保存后由补丁 `rotate_after_save` 立即快照（硬链接）；"保存完成、快照之前崩溃"的那个由续跑启动前的
  `prune.snapshot_adapters` 补上；从头重训前旧的 `adapters/` 整体改名留档，不会混进新轨迹。`prune` 只删分片，不动快照。
- 步数不能中途改：`TOTAL_STEPS` / `SAVE_FREQ` / `TEST_FREQ` 都在 `overrides` 里，`same_run_config` 不同即拒绝（计划审查已确认，我补了用例）。
- `R2_KEEP_CKPTS`：v6 缺省 2（`run_condition.sh`）——第一次保存完成之后，保存窗口内的崩溃都从上一个检查点续跑；1 时同样的崩溃从头重训。
  这正是 19:00 裁决的起因：v6 的正式训练现在只允许 2（§5b）。
- **先导的形状（TOTAL = SAVE = 50）**：只在最后一步保存一次，保存完成之前的任何中断都没有可续跑的检查点，**不论 KEEP 是 1 还是 2 都从头重训**。

### 4.2 发现并修掉的一处口子
`pipeline.train()` 见到 run_state 判为 `done` 的运行目录就直接返回它的 `final_adapter`，不经过 launch——也就不经过 `same_run_config`。
`run_state.training_state` 判 `done` 时也不比较步数。于是"目录里已有一个步数/条件/种子不同的已完成运行"会被当成这次的结果沿用
（验收端 R23 事后能查出步数，但那已经评完了）。修法：`pipeline.check_done_run()`，**只在 `R2_TASKSET=v6`** 时核对 `run_config.json` 记录的
条件、数据种子、总步数就是这次要的，不同或缺记录即拒绝；v5 不变。`export` / `finalize` / `resume` 状态本来就会走 launch 的检查。

### 4.3 发现的一条危险的旧文档建议（已改）
README「磁盘预算」原文建议空间不够时"先删除已完成运行的中间 adapter（adapters/step_50、step_100）"。v6.2 的 N1 在 main 末尾要用 C-hi、C-lo 的
这两个快照，照旧建议做会让 N1 报"缺中间检查点"。README 与清单都加了"v6.2 不要删"。

### 4.4 新增用例（`rl/tests/test_v6_2_launch.py`，替身 verl 沿用第一阶段复核的 `FakeVerl`）
- 先导形状（total=save）：6 个崩溃点 × KEEP 1/2，全部恢复；保存完成前崩溃 → 从头重训并留档，保存完成后崩溃 → 只做后处理不再启动 verl。
- 主实验形状（total=3×save，保存步同时验证）：12 个崩溃点 × KEEP 1/2，三个快照齐全且属于同一条训练轨迹
  （续跑点及之前的来自崩溃前的会话，之后的来自续跑的会话；从头重训时三个都来自重训的会话）。
- KEEP=2 在第一次保存之后从不从头重训；登记的步数与 SAVE_FREQ 经 launch 到达 verl 覆盖项并通过验收端的 `check_run_overrides`；
  改步数/保存频率/学习率/种子都不算续跑；已完成目录的核对（v6 拒绝、v5 不看）。
KEEP=1 的那些行是直接调 `launch.execute` 跑的（在 `launch.main` 的拒绝之下一层），留着是为了把"1 会从头重训、2 不会"这件事钉住；
经 `launch.main` / `pipeline.train` 的入口，v6 正式训练给 1 会被拒绝（§5b 的用例）。
这些用例走的是替身 verl，证明的是 launch / run_state / prune / export_adapter 这一侧的逻辑；真实 verl 的保存顺序与补丁挂点没有在本轮重新上机验证
（12-10 的 v6.1 冒烟走过 save_freq=2 的轮换与 kill→续跑）。

## 5 训练中断的处置与披露（18:27 的裁决，待用户确认）

- 文档：裁决原文写进 `README_AUTODL.md`「v6.2 修订」§9 与 `AUTODL_CHECKLIST.md` §12.5 的处置表（并标"待用户确认"）。预注册条文由验收智能体写。
- `launches.jsonl` 每行有什么（只追加）：

  | `event` | 字段 | 现状 |
  |---|---|---|
  | `launch` | `time`、`state`（fresh / restart / resume）、`resume_from`（续跑的检查点步；从头为 null）、`keep`、`guard` 等 | v6.1 就有 |
  | `launch` | `total_steps`、`ledger`（启动时账本概况；`last_train_step` = 被中断那一段最后封印的训练步） | **本轮新增，只在 v6** |
  | `restart_from_scratch` | `time`、`reason`、`archived`（各残留目录改名后的名字）、`deleted_shards`、`freed_bytes` | v6.1 就有 |
  | `interrupted` | `time`、`reason`、`returncode`、`ledger` | **本轮新增，只在 v6**；verl 以非零退出码结束、因磁盘不足被 launch 停掉、Ctrl-C 时写 |
  | `final_seal` | `time`、`step` | v6.1 就有 |

  **中断时已完成的步数**：能记到——下一次启动的 `launch.ledger.last_train_step`（以及 `interrupted.ledger.last_train_step`）。
  **原因**：verl 自己崩溃时记退出码；launch 进程本身被终止（机器被停、`kill -9`）时来不及写 `interrupted` 行，原因只能看 `train.log` 末尾——
  这种情况汇总里 `reason` 为 null，报告里要如实写"未记录"。
  也可以直接从账本读：两条会话边界（`kind` = `abort` / `resume`）之间最后一条 `kind = seal` 且 `validation` 为假的行的 `step`。
- 汇总命令：`python -m rl.autodl.run_state <运行目录>` → `launch_summary()`：`starts`、`fresh`、`restart_from_scratch`、`resume`、`interruptions`、
  每段会话的 `state / resume_from / ended / completed_step / reason / returncode`、`final_seal_step`。旧格式的 `launches.jsonl` 也能读（步数为 null）。
- **被中断的那一段留在哪里**（给验收智能体定收哪些）：
  - `rewards.jsonl`：**原地保留、接着追加，不移走、不覆盖。** 下一段会话第一次写入时先写一条 `abort` / `resume` 控制行作边界。
    用例 `test_interrupted_session_ledger_stays_in_place_after_restart`：从头重训后，边界之前的两步训练记录与之后重训的两步都在同一个文件里。
  - `train.log`、`launches.jsonl`：只追加。
  - 从头重训时：`adapters/`、`rollouts/`、`validation/`、`metrics/` 改名为 `<运行目录>/<名字>.stale-<UTC>/`；未被 tracker 指向的检查点移入
    `<运行目录>/checkpoints.stale-<UTC>/`（FSDP 分片删除，小文件留下）。
  - 续跑时：不改名；被重放的步的 `rollouts/<步>.jsonl`、`validation/<步>.jsonl` 被同名新文件覆盖（verl 以 `w` 方式写），它们的奖励行仍在账本里；
    `metrics/` 每次启动一个新文件。
  - 诊断副本会带回 `rollouts/validation/metrics` 的 `.stale-*` 留档，不带 `adapters.stale-*` 与 `checkpoints.stale-*`；正式回传收不收由验收端决定。
- 验收端已按这个格式写了 `collect.launch_problems` / `run_launches`（我读过，与实现一致；它要求每条 launch 行的 `total_steps` 等于登记值、
  最后一个事件是 `final_seal`）。为后一条补了一个口子：launch 是先封印账本、再记 `final_seal` 这一行，两步之间崩溃会留下"账本已终结、
  启动记录没有收尾"的目录，而之后的启动走 done / export，不再经过记这一行的地方。`run_state.ensure_final_seal_event()` 在这种情况下补记一行
  （带 `repaired=true` 与 `note`，步数取账本最后封印的训练步），由 `launch.execute`（done / export）与 `pipeline.train`（done）调用，只在 v6。
- 流程本身没有新增限制："不得因训练奖励的走势而人为中止后重训"是纪律，代码判断不了中止的动机；代码能保证的是每次启动都留痕、
  同一目录里配置或种子变了就拒绝继续、以及（见 §5b）保存之后总有检查点可以续跑。

## 5b v6.2 的正式训练必须 `R2_KEEP_CKPTS=2`（19:00 的裁决）

- 起因（我 18:58 报告的冲突）：中断规则写"发生在某次保存之后 → 从该检查点续跑"，验收端 `collect.launch_problems` 第 2 条据此不允许已有检查点之后
  再从头重训；而 `R2_KEEP_CKPTS=1` 在保存下一个检查点之前先删旧的，写新检查点的窗口内崩溃只能从头重训（用例
  `test_keep2_never_restarts_from_scratch_after_the_first_checkpoint` 把 1 与 2 两种情形都钉住）。
- 实现（都只在 `R2_TASKSET=v6` 且不是冒烟）：
  - `launch.check_keep_v62()`，由 `launch.main()` 调用（`--check` 也查，所以 `run_all.sh check` 会报）：不是 2 即拒绝，报错写明原因与"不得改成 1"。
    `run_condition.sh` 在 v6 下的缺省本来就是 2，所以只有显式设成 1 才会撞上。
  - `pipeline.train()`：环境里显式给了不是 2 的值，在起训练之前就拒绝；磁盘预检改成按 `keep=2` 的预算（此前 pipeline 这一道按环境里的值算，
    环境里没设时是按 1 份算的，真正按 2 份算的只有 launch 里那一道）。
  - `disk.check` 在 v6 的 train 阶段空间不足时，提示由"改用 R2_KEEP_CKPTS=1 或扩容"改成"不得改成 1：先清理旧产物或扩容"。v5 的提示不变。
  - 冒烟不受此限；v5 不受影响（有用例）。
- **磁盘预算是否已按 KEEP=2 算**：`disk.check('train', keep=2)` 与 `peak_estimates(2)` 第一阶段就有，数值没有动；本轮做的是让 v6 的正式训练
  两道预检都用 `keep=2`，并在预算表"可恢复检查点"一行写明"每份 18.2 GB；v6.2 的正式训练固定 2 份（36.4 GB）"。
- **按现有预算表，主实验单个运行的峰值占用**（`python -m rl.autodl.disk --table` 的 `run_peak_gb.keep2`，新加的 `disk.run_peak_gb(2)`）：

  | 项 | GB |
  |---|---:|
  | 两份可恢复检查点并存（2 × 18.2） | 36.4 |
  | L3 编译缓存 `$R2_RUNTIME_DIR/cache` | 4.0 |
  | 三个 adapter 快照（step_50 / 100 / 150） | 1.6 |
  | rollout / 验证落盘 + 指标 + 账本 + 日志 | 0.4 |
  | **单个 150 步运行自身的峰值** | **42.4** |
  | 加数据盘安全余量 8.0 → 启动前要求的空闲空间（`train_need_gb(2)`，`disk.check` 按它拒绝） | **50.4** |
  | 运行结束、prune 之后留下（adapter 快照 + 日志） | 2.0 |

  **整个流程需要多少空闲**（你没有问，但和"63 GB 够不够"直接相关）。每个正式训练运行启动前都按 50.4 GB 预检（先导只在结束时保存一次、
  实际只有一份检查点，但预检不区分）；运行结束后留在盘上的是先导约 0.9 GB、每个 150 步运行 2.0 GB，全部评测输出合计约 0.6 GB（估算）；
  L3 编译缓存在每次训练、每次评测结束后都清掉，不累积。从**现在（先导之前）**算起，要让下面这个运行通过启动前预检，数据盘空闲至少要有：

  | 要启动的运行 | 需要的空闲（GB，估算） |
  |---|---:|
  | 先导（C-hi，50 步） | 50.4 |
  | 主实验第 4 个条件（即跑完先导 + 主实验） | 50.4 + 0.9 + 3 × 2.0 + 0.6 ≈ **58** |
  | seeds 阶段第 1 / 2 / 3 / 4 个追加运行（按 `R2_EXTRA_SEEDS=43,44`、缺省的 C-hi / C-lo 计；要不要跑以预注册为准） | ≈ 59.9 / 61.9 / 63.9 / **65.9** |

  服务器此刻约 63 GB 空闲：按预算表**够跑完先导与主实验（富余约 5 GB），不够跑完 seeds 阶段**——第 3、第 4 个追加运行会在启动前预检被拒绝
  （差约 1–3 GB）。要跑 seeds 就得再清理出至少约 3 GB，实际应留更多。整盘口径的最坏时刻（主实验第 4 个条件训练中，含模型、数据等常驻项）是
  `peak_gb_keep2.train` = 57.8 GB，不含余量。
  这些数都是**按源码估的上界、没有实测**（检查点 18.2 GB/份是估算）。预检用的就是这些常数：检查点实测更小也不会自动放宽。手头若有此前冒烟回传的
  `pruned.json`，其中的 `freed_bytes` 是运行结束时删掉的检查点的实测字节数，可以据此校准 `disk.CHECKPOINT`——那是改预算常数，要在冻结之前由你决定；我没有改。
  README「v6.2 修订」§9 与清单 §12.5 写的是同一套数（19:13–19:16 我把那两处原来只写"主实验约 58 GB"的句子补上了计算起点与 seeds 阶段的 66 GB；只改了文字）。
- 文档：README「v6.2 修订」§9 写了规则、原因、上面这些数；v6 一节"检查点默认 2 份并存"后加了 v6.2 的硬性要求；清单 §10.0 把
  "未扩盘前只能显式 R2_KEEP_CKPTS=1"改掉，§12.0 提醒把 §0.2 环境文件示例里的 `R2_KEEP_CKPTS=1` 改成 2，§12.5 加了"先导之前、主实验之前各做一次"
  的磁盘核对（命令、预期、"空间不够由总控/用户决定清理什么，不得改成 KEEP=1"）。
- 留意：清单 §0.2 的环境文件示例本身（v5 时代写的 `export R2_KEEP_CKPTS=1`）我没有改——那段 heredoc 有用例在解析，而且 v5 仍然用它；
  照抄它跑 v6.2 会在 `run_all.sh check` 被拒并得到明确提示。

## 6 文档与预算表
- `disk.py`：模块说明加 v6.2；预算表"合并评测临时模型"一行标成只有 v5，新增一行"分布口径评测输出与 chain-check/"（0.6 GB，**估算，未实测**）；
  `peak_estimates()` 多一个键 `eval_runtime_lora`（v6.2 评测期 16.1 GB）。`STAGE_DATA_GB` 与各项检查的数值没有动。
- `smoke.py` / `sync_check.py`：说明与失败提示里的"合并 adapter"改成"带 adapter 的服务（v5 合并 / v6.2 运行时挂 LoRA）"；键名
  `closer_to_merged` / `exact_match_merged`、文件名 `merged.jsonl` 不变（有用例断言）。
- `README_AUTODL.md`：v5/v6 小节里 9 处就地加注（顶部提示、门禁、冒烟、磁盘表由 `disk.py` 重新生成、峰值与"不要删中间 adapter"、启动前检查、
  手工示例、R2-M4 清单、v6 一节的放行与 underpowered 说法），末尾新增「v6.2 修订」12 小节：起点模型与采样参数、运行时 LoRA、两种口径、手工评测、
  链路保真检查（环境变量表、文件、history、对照、处置）、P1、先导前检查（P2/P3）、G1 之后怎么走、训练中断、诊断回传、冒烟与彩排、只能在 AutoDL 验证的项。
- `AUTODL_CHECKLIST.md`：§6、§8、§10 就地加注；新增 §12（12.0 差别、12.1 起点模型与 M8、12.2 P1、12.3 P2/P3、12.4 冒烟与彩排、12.5 先导与主实验
  的预期日志与处置表、12.6 事实核对）。原有被用例断言的文字（tmux/nohup 写法、环境文件 heredoc、§0.3 等）没有动。
- `run_all.sh`：注释更新；v6 分支里 `R2_PILOT_ACCEPTED` 非空除 `collect` 外一律拒绝（此前放行 main/seeds），提示改成 v6.2 的说法。v5 分支不变。
- G1 的写法：按 17:51 给的两句原话写入 README 与清单（underpowered / failed 停止并保留记录、其他做法须修订预注册；invalid 只许
  `python -m rl.v6.rejudge`，`<原评测目录名>-rj<N>/<split>`，N ≤ 3）。
- 文档里凡是 GPU 上的预期输出都标了"未实测"；README「v6.2 修订」开头与清单 §12 开头各有一句总的说明。

**P2/P3 与 rejudge 的步骤（18:43 的要求）**：`PREPILOT_USAGE.md` 18:46 出现，已据它补全，不再是"以 --help 为准"的占位写法。
- README「v6.2 修订」§7：定位、三条约束（只评预留题 / 请求参数不可调 / 声明了 adapter 必须 `--blind` 及四种防呆）、环境变量、
  **起服务的两种写法**（只有起点模型；起点模型 + 运行时挂 adapter——这一段是我写的）、四个子命令与不用模型的对照、两条示例、输出目录与 `summary.json` 里要看的量。
- 清单 §12.3：从起服务到 π_SFT 三种提示、`export`、`v3`、换成带 adapter 的服务、盲评、`readiness` 的整段命令，预期、失败处理、交回什么。
- G1 为 invalid：README §8 与清单 §12.5 的处置表按用法文件 §7 写（不调用模型、`R2_CACHE_DIR` 指向评测缓存、`-rj1 … -rj3`、pre 一侧同理、
  然后原样重跑 `run_all.sh pilot`——训练与两份评测已完成会被跳过，只重算判据）。
- 我没有运行 `prepilot` / `rejudge`（评测智能体的代码），文档里它们的命令照抄用法文件；服务一侧的命令没有在 GPU 上执行过。

## 7 v5 不变的证据
- 差分（`/tmp/bv61` 对 `/tmp/bv62`，五组 v5 环境）：`launch.values()`、`overrides()`、`run_config()` 的键与取值、`serve.arguments()` 逐项相同，
  差异只有两类——奖励源码哈希表里别人名下的文件，以及覆盖项里带源树绝对路径的 `custom_reward_function.path`。`run_config` 的键顺序相同。
- `config_check.check_resolved(cfg, table)`（不给 `sampling`）与 v6.1 相同：有参数化用例证明偏离的采样键在 v5 下不被检查。
- `launch.main()` 在 v5 下：解析结果里温度是 0.7 也照 v6.1 的行为启动，`run_config.json` 没有新字段（用例）。
- `pipeline.evaluate_merged` 的源码哈希仍被第一轮的用例钉住；`check_done_run`、`launches.jsonl` 的新增记录、`run_all.sh` 的新拒绝都只在 v6
  （v5 下 `launches.jsonl` 的事件与键集合有用例钉住）。
- 对 v5 也可见、但不改变训练/评测/判分流程的改动：`disk.py --table` 的文字与多出的一行一键；`smoke.sync_agreement` 失败提示的措辞；
  `diagnostic_copy` 的密钥处理与不带 `served.jsonl`（你 17:20 的改动本来就对两个版本都生效）；`chain_check` 不在 v5 路径上。

## 8 文件

| 文件 | 相对 v6.1（两轮合计） | 本轮改动 |
|---|---|---|
| `rl/autodl/config_check.py` | +94 −2 | M8 |
| `rl/autodl/launch.py` | +74 −9 | M8；`check_keep_v62`；`record_interruption`；launch 行的新字段（只在 v6） |
| `rl/autodl/run_state.py` | +81 −0 | `read_events`、`launch_summary`、`ensure_final_seal_event`、命令行；说明 |
| `rl/autodl/pipeline.py` | +338 −5 | history / 对照的接线、`check_done_run`、KEEP=2 的预检、`redact_secrets` 与 `diagnostic_copy`、说明 |
| `rl/autodl/chain_check.py` | 新文件 777 行 | 对照、history、`reference_totals`、`evidence_problems`、check.json 新键、`--contrast-base` / `--history` |
| `rl/autodl/chain_prompts.py` | 新文件 161 行 | 本轮新增 |
| `rl/autodl/disk.py` / `smoke.py` / `sync_check.py` | +33 −9 / +12 −7 / +3 −1 | 文案；`peak_estimates` 多一个键；`run_peak_gb`；v6 下磁盘不足的提示不再建议改用 1 |
| `rl/autodl/run_all.sh` | +11 −7 | 注释；v6 下拒绝 `R2_PILOT_ACCEPTED` |
| `rl/autodl/README_AUTODL.md` / `AUTODL_CHECKLIST.md` | +266 −13 / +262 −7（现 612 / 734 行） | 见 §6 |
| `rl/tests/test_v6_2_serving.py` | 1923 行，68 个函数 / 106 例 | 本轮 +16 例 |
| `rl/tests/test_v6_2_launch.py` | 新文件 772 行，33 个函数 / 91 例 | 本轮新增 |
| 不进包：`agents/framework/rollout_truncation_check.py`、`test_rollout_truncation_check.py` | 新文件 | 本轮新增 |

本轮没有动：`serve.py`、`eval_identity.py`、`configs/eval_model.sh`（第一轮的改动原样）、`prune.py`、`export_adapter.py`、`run_condition.sh`、`defaults.json`
等其余 `rl/autodl` 文件（后者与 v6.1 逐字节相同）。**没有动任何别人名下的文件。**
新文件 `rl/autodl/chain_prompts.py` 会自动进包（`rl/autodl/*.py` 在白名单目录里）；`BUNDLE_FILES_v6.json` 与冻结清单需要在定稿时重做。
整包内容扫描（含源树路径与测试密钥的各种编码）命中 0。

## 9 测试

```
cd /tmp/bv62 && . /tmp/env62.sh && PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest rl/tests -q -p no:cacheprovider
  17:31  675 passed, 20 skipped                 （本轮开始时）
  18:21  8 failed, 810 passed, 23 skipped        失败都在 test_v6_e2e.py / test_v6_2_full_e2e.py / test_v6_2_prepilot.py（别人在改，如 NameError: Path）
  18:33  1 failed, 821 passed, 23 skipped
  18:39  1 failed, 821 passed, 23 skipped        test_v6_2_full_e2e.py::test_v62_full_bundle_end_to_end：调用链 gate.decide62 → outputs.pilot_gate →
                                                 collect.verify_eval（"评测清单哈希不符 M6"），全在 rl/v6；collect.py 18:36 在改、该测试停在 17:17
  18:52  1 failed, 824 passed, 23 skipped        同一个测试，正被改写（第 174 行 launches.jsonl 的断言）；18:57 单独重跑通过
  19:03  4 failed, 832 passed, 23 skipped        test_v6_2_gate_stats / test_v6_gate_prereg（3 个：预注册文件与 prereg.py 19:00:28 正在重写）、
                                                 test_v6_l3check 1 个；19:04 把这三个文件单独重跑：52 passed
  19:07  836 passed, 23 skipped                  （最终的全量）
  19:14、19:16  197 passed, 4 skipped            19:13–19:16 改了 README 与清单里磁盘核算的两句文字，每次改完只重跑我名下两个文件 + test_phase1_fix.py 里读清单的 4 个用例
                                                 （没有再跑全量：全量会写发布记录，而别人正在同时跑）；rl/releases 前后都是 116 个

只跑我名下的两个文件（197 例）：
  系统 python3（无 torch）            193 passed, 4 skipped
  /home/claude/work/pv（torch 2.8 CPU、transformers 4.57.1、peft 0.17.1）   196 passed, 1 skipped

不进包的用例（agents/framework）：系统 python3  14 passed, 6 skipped；pv  20 passed
```
- 23 个跳过 = 本轮开始时的 20 个 + 我新增的 3 个：`test_m8_real_verl_resolved_config`（要 verl）、
  `test_reference_contrast_forward_equals_a_base_only_reference` 与 `test_chain_prompts_token_counts_use_the_reference_rendering`（要 torch；pv 下都过）。
- 中途别人引起的失败我逐个看过调用链与报错，都不经过 `rl/autodl`；18:07 `test_v6_2_gate_stats.py` 一度有 10 个失败
  （`g1() missing 1 required positional argument: 'expected_uids'`），是 `gate.py` 改了签名而测试还没跟上，后来消失。
- 清理：`/tmp/bv62` 与 `agents/framework` 下没有 `__pycache__`（每次都带 `-B` 与 `PYTHONDONTWRITEBYTECODE=1`）。全量测试里的打包用例每跑一次会往
  `rl/releases/` 写 3 个发布记录；我本轮每次全量之后用包装脚本删掉"本次运行时间窗口内新出现的"记录，现有 116 个与本轮开始时相同
  （12-17 的那些是其他人与我第一轮留下的，分不清归属，没有动；你已说定稿前统一删到只剩 12-10 的 3 个）。
  **一处要说明**：19:05–19:07 那次脚本删了 6 个而不是 3 个——有人同时在跑全量，脚本按时间窗口判断，分不出是谁的，另外 3 个是那位的。
  若有人在 19:07 前后看到 `rl/releases` 相关的偶发失败（找不到刚写出的发布记录），原因在此，重跑即可。`/tmp/bv61` 没有新增文件。
  我的临时文件都在 `/tmp/fw_scratch/`（包装脚本、差分输出、P1 演示、小模型临时目录），不影响任何人，可整体删除。

## 10 云端测不到的
1. 真实 verl 的 `--cfg job --resolve` 结果通过 M8 断言（云端只用源码里的缺省配置文件拼出来验过）。
2. 训练 rollout 实际不截断：要在服务器上用 E6（或彩排）第 1 步的落盘 + 起点模型跑事实核对脚本。4B 模型上重新分词与 bf16 的影响有多大没有数据。
3. 链路保真检查在真实模型上的一切数值：正向一致率、起点模型底噪、两种反向对照、对照前向（`disable_adapter`）在 4B fp32 上的耗时与显存、
   `auto` 设备选择在评测服务占着一块卡时的实际表现。P1 是它第一次在 GPU 上运行。
4. 运行时 LoRA 整链（pipeline → serve → eval_model.sh → rl.v6.eval），第一轮就没有在 GPU 上跑过，本轮也没有。
5. vLLM 启动日志里密钥的实际格式（我按字段形态写了正则，覆盖 `'api_key': 'x'`、`api_key=['x']`、`--api-key x`；真实行长什么样只有你在服务器上见过）。
6. 固定提示文件在正式密钥下的内容、每条的 token 数、摘要。
7. `launch.record_interruption` 在真实崩溃（OOM、Ray 退出）下记到的退出码与原因是否够用。
8. 文档里的 P1、手工评测、彩排步骤没有一条在 GPU 上执行过；清单 §12.2 的 `/v1/models` 返回结构（LoRA 模块带 `parent`）是按评测智能体代码里的说法写的。

## 11 需要决策智能体处理或知悉的事

| # | 事项 | 我的建议 |
|---|---|---|
| 1 | **P1 用哪个 adapter**：必须是从登记的起点模型（π_SFT v3）训出来的 RL adapter。E6 / E9 若是别的起点，参考模型与它对不上 | 先确认 E6 的起点；不是 v3 的话，P1 排在 P2 的预演训练之后，用预演训出来的 adapter |
| 2 | 总一致率的检出力（计划审查的意见）是经验问题：若 A′、B2 与 A 之间没有间隔，现条文的判据分不出"adapter 没挂上" | P1 量完再定；要改成看 `adapter_effect` 属于改条文，待用户确认 |
| 3 | 训练中断规则待用户确认；预注册条文由验收智能体写。launch 进程被直接终止时原因记不到 | 报告模板里留"未记录"一栏；想更细可以让 pipeline 在阶段失败时也往 `launches.jsonl` 记一行（本轮没做） |
| 4 | 冒烟阶段没有改，仍在 15 道 dev 题上评冒烟 adapter | 文档已写"只在测试密钥的独立部署里做"；要不要在代码里对"正式密钥 + v6 + smoke"直接拒绝，是流程上的新限制，等你定 |
| 5 | `BUNDLE_FILES_v6.json`、冻结清单：新增 `rl/autodl/chain_prompts.py`，多个文件内容变了 | 定稿时重做（你已安排） |
| 6 | 事实核对脚本不在包里 | 上机时单独上传 `rollout_truncation_check.py` 到 `/root/autodl-tmp/`（清单 §12.6 按这个路径写的） |
| 7 | README 第 13 行"launch.py 的 55 个覆盖键"是历史数字，现在 v5 是 58 个（清单 §1.2 写的是 58） | 没改这句历史记录；需要的话我下一轮改 |
| 8 | `check_done_run` 只比条件、种子、总步数，不比基座摘要 | 基座由 `stages.init_model_ready` 与验收端的 `base_sha256` 核对覆盖，我认为够了 |
| 9 | 事实核对脚本里截断集合的定义对照的是 vLLM v0.11.1 的文档页（0.11.0 的没查到） | 脚本同时报字面口径的两个数；结论的区分度不依赖这个细节（截断时集合外计数为 0，两种定义下都是） |
| 10 | 磁盘：按预算表，从先导之前算起跑完主实验要约 58 GB 空闲、连 seeds 阶段要约 66 GB；服务器现有约 63 GB → 主实验够（富余约 5 GB），seeds 的后两个追加运行会被预检拒绝 | 先导之前把旧探索产物清理到明显高于 66 GB（或决定 seeds 之前再清一次）；有冒烟的 `pruned.json` 就用实测值校一下 18.2 GB/份 |
| 11 | KEEP=2 的规则对冒烟不生效；`settings.TRAINING_ENV` 里没有 `R2_KEEP_CKPTS` | 要不要把它也登记进预注册的训练设置（验收端从 launch 行的 `keep` 字段可以核对每次启动都是 2），由你和验收智能体定 |

## 12 自行决定、且规格里没有的东西（便于你否决）
1. 对照前向与 `adapter_effect` / `base_reference`（只报告）；`R2_CHAIN_CHECK_CONTRAST` 缺省打开。【18:27 已同意】
2. `evidence_problems()` 纯函数；`check.json` 的 `kind` / `version`。
3. `collect` / `reference` 失败时 pipeline 也记历史行。【17:48 已同意】
4. `redact_secrets()` 的形态匹配；任何层的 `served.jsonl` 都不带回。【18:27 已同意】
5. `run_all.sh` 在 v6 下提前拒绝 `R2_PILOT_ACCEPTED`。【18:27 已同意】
6. `pipeline.check_done_run()`。【18:27 已同意】
7. 事实核对脚本的"用模型重算"模式与四种结论的阈值（期望下限 30、±4σ 加 5% 容差）。
8. `launches.jsonl` 的 `interrupted` 行、launch 行的 `total_steps` / `ledger`、`run_state.launch_summary()` 与命令行；这些只在 v6 记。
9. `disk.py` 新增的那一行 0.6 GB 是我估的（每题 8 个回答含原始回答，约 15 个模型评测合计），没有进任何检查的数值。
10. `chain_check.check()` 读不到输入文件时由原来的未捕获异常（退出码 1）改为"输入不自洽"（退出码 2，并记历史）。
11. `run_state.ensure_final_seal_event()`（启动记录以 final_seal 收尾的补记，带 `repaired=true`）。
12. `pipeline.train()` 的磁盘预检在 v6 正式训练下改按 `keep=2`；`disk.run_peak_gb()` 与 `--table` 多打印的 `run_peak_gb` / `train_need_gb`。
