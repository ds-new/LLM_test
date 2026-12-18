# v6.2 第二轮交付说明 —— 验收智能体（2026-12-17 19:10）

对应规格：`/home/claude/work/agents/v62/SPEC_V62_R2.md` 的 §0（归属）、§1（G1 的最终写法）、§2（验收端补查与统计补充），
以及决策智能体在本轮中途追加的事项（17:33、17:35、17:49、17:50、17:52、18:28、19:01 七条消息）。工作副本：`/tmp/bv62`。

## 0 结论

1. 规格 §1、§2 归我的条目全部实现并有用例。决策智能体 18:28、19:01 追加的两件事（链路检查历史的三种记录分开披露；训练中断的条文与
   验收端核对、正式训练保留两个检查点）也已做完，没有留"半做"的项。
2. 计划审查里"未拦下"的 S1、S2/S2b、S3a–c、S4a、S6、S7、S8、S9 现在都被拦下，每条都有本仓库里的用例（§7 对照表）。
   S5（同一 adapter 换一个实验目录重新评测）不在本轮的清单里，验收端在一个回传包之内仍然看不到它，见 §9。
3. 全量测试 **836 passed, 23 skipped，无失败**（19:04 与 19:09 各跑一次，结果相同；命令与输出见 §6）。不留 `__pycache__`；`rl/releases` 是开工时的 116 个文件。
4. 预注册仍是草稿（`prereg.STATUS = 'draft'` 未动）。新的草稿摘要：
   `7f94c8837a68206f7ca9c0e5e217e7d2b685cddda0aae72a623826a7745eb6b1`。
   `prereg.pending()` = `['chain_min_rate', 'chain_prompts_sha256', 'n3_margin', 'rq1_power_v6_2']`。
   `pending_human` 共 19 条，其中 13 条以"待用户确认（第二轮"开头；没有一条写成已批准（全文见 §5）。
5. 统计实现没有动：G1 在没有 infra 回答时的数值与第一轮逐位相同（发生器、2000 次、种子 20261127、排序后下标 10 都没变）；R16 主检验
   （`stats.paired_bootstrap`）一行未改。两者各有一组写死输入与期望输出的对照用例。
6. 需要决策智能体定夺或转达的事有 6 件，列在 §10。最要紧的一件：链路检查的判定只看总一致率，它对"服务端没有用上 adapter"几乎没有检出力
   （50 步 LoRA 与基座的首选 token 差别很小）；框架已把对照量 `adapter_effect` 写进 check.json，但只报告。先导的 failed 不可重跑，
   所以建议把"服务端输出更像只有基座"升为阻断条件——这改的是预注册，须用户定。

## 1 规格 §1：G1 先导门的最终写法

| 规格条目 | 做法 | 位置 |
|---|---|---|
| §1.1 M1：四份先导评测都必须是模型评测；pre = 阶段 pre、无 adapter、基座 = 登记的 π_SFT；post = pilot_post、训练种子、adapter = 先导运行的 final_adapter；主实验的 pre-\*、post-\*、N1 同理；服务器端与 Mac 端都查；不设放宽开关 | `model_identity`（`options.policy == 'openai'` 且 `evaluation_identity` 是字典，否则报错"不是模型评测"）；`pre_binding`、`pilot_binding`、`eval_binding`、`main_bindings` 不再对非 openai 的清单放行；`check_base` 核对基座摘要；`verify` 对包里每一份评测（含重判目录）都调用 | `rl/v6/collect.py` |
| 同上，服务器端 | `gate.decide62` → `outputs.pilot_gate` → `collect.pilot_pre_check` / `collect.pilot_materials`，与验收端同一批函数；训练开始之前的 `stages.write_pre_check` 也走这里 | `rl/v6/gate.py`、`outputs.py`、`stages.py` |
| §1.1 M6：评测所用清单必须等于规范清单；正式阶段拒绝 `R2_EVAL_SETS_DIR`；测试用替换登记规模常量 | `canonical_manifest(split, key_kind)` 用本机密钥调用 `tasks.make_eval_manifest`（按 `tasks.DEFAULT_PER_CELL`）重算；`verify_eval` 比对评测清单里的 `eval_set_hash` 与随包副本；`settings.check_bypass_env` 在任何阶段见到 `R2_EVAL_SETS_DIR` 非空即报错；`stages.eval_sets_dir` 删除 | `collect.py`、`settings.py`、`stages.py` |
| §1.1 M3：`limit_per_cell` 为空；F-TUN 题目集合 = 规范清单的 F-TUN 集合；每题恰好 8 答；删 `G1_MIN_TASKS` 与"< 80 题 → underpowered" | `verify_eval`：`limit_per_cell` 非空即报错，题目集合必须等于规范清单；`gate._g1_uids` / `gate.g1(pre, post, expected_uids)`（第三个参数必填）：集合不等、空集、回答数不是 8 都报错；`G1_MIN_TASKS`、`G1_MAX_INFRA_FRACTION`、`decide_v62` 已删 | `collect.py`、`gate.py` |
| §1.2 M2：pre 格式合法率下限 95%，训练前判定并落盘，不达标不训练 | `G1_MIN_PRE_FORMAT_RATE = Fraction(19, 20)`；`gate.pre_check`；`stages.write_pre_check` 在两份 pre 评测完成后立即写 `<实验>/pilot_pre_check.json`（格式率、回答数、infra 回答数、题数、两份 pre 评测各自的题目清单哈希、评测清单哈希与签名链摘要、规范清单的哈希与题数、预注册摘要）；`stages.pilot_stage` 不达标 → `decide62` 写 `pilot_gate.json`（status = underpowered，stage = pre_check）→ `PilotRejected`，不启动训练 | `gate.py`、`stages.py`、`collect.pilot_pre_check` |
| §1.2：`decide62` 与 `verify` 重算 pre_check 并比对落盘文件；先导回传包要带它 | `collect.check_pre_check_file`（由 `outputs.pilot_gate` 调用）；`required()` 的顶层必需文件加 `pilot_pre_check.json`；另有 `collect.verify_pre_check`（命令行 `--verify-pre-check`），供 pre 条件不达标、没有先导运行可回传时核对 pre 一侧 | `collect.py`、`outputs.py` |
| §1.3 统计量不变 | `gate.g1_family` 的重抽部分没有改：`random.Random(20261127)` 逐题 `randrange`、2000 次、排序后下标 10。`test_g1_numbers_without_infra_are_bitwise_those_of_round_one` 用第一轮算法的独立副本逐位核对 | `gate.py` |
| §1.4 M4：infra 回答按上下界插补；W / B 用同一组重抽下标；两种插补的 Δr、下界与两侧 infra 回答数都写出 | `gate._imputed`、`g1_family`（顶层的 `delta_r / ci99 / ci95` 是最坏插补的值，另有 `worst`、`best`、`infra_answers = {pre, post}`、`infra_tasks`）；`g1_status`：B 不达标 → failed；pre 格式 < 95% → underpowered；W 达标 → passed；其余 invalid（次序由决策智能体 17:50 裁决） | `gate.py` |
| §1.4：invalid 的补救只有对同一批已签名的回答重新判分；重判后仍 invalid 由人裁决；failed 不可重跑 | 重判目录 `<原目录>-rj<N>`（N ≤ 3）：`outputs.rejudge_levels`、`collect.check_rejudge`（清单除 `rejudge_of` 外逐键相同、`rejudge_of` 指向前一级的签名链与清单哈希、infra 回答数相符，行由评测端的 `rejudge.compare` 逐题比对）；`outputs.pilot_gate` 逐级重算，前一级不是 invalid 而存在下一级目录即报错；`gate.write_gate` 只在"落盘状态 invalid、重判级数升高、旧内容等于新结果的 `rejudge_history` 对应项、预注册摘要相同"时覆盖 `pilot_gate.json`；`stages.pilot_accepted` 只放行 passed | `outputs.py`、`collect.py`、`gate.py`、`stages.py` |
| §1.5 条文随之改写 | `pilot_gate.status_v6_2`、`pilot_gate.g1`（compliance、pre_condition、infra_imputation、status_order、underpowered、invalid、failed、readiness、honest_statement）；`amendments_v6_2.details_filled_at_implementation` 写明 G1 的两个出口"本轮新写、待用户确认" | `rl/v6/prereg.py` |

## 2 规格 §2：验收端补查与统计补充

| 规格条目 | 做法 | 位置 |
|---|---|---|
| S4a：模型评测的 `max_tokens` = 1024、`retries` = 登记值；原口径 temperature = 0 | `settings.EVAL_MAX_TOKENS = 1024`、`EVAL_RETRIES = 2`、`T0_TEMPERATURE = 0`；`collect.check_eval_options` 只接受登记的两种口径，逐项核对（含分布口径的 K、温度、采样参数、600 秒超时；类型也核对：`max_tokens = True`、`retries = 2.0` 这类写法不认） | `settings.py`、`collect.py` |
| S9：逐行、逐回答由 `scores` 重算派生量 | `collect.check_row`：`E.derived_from_scores` 比 `reward / l3_pass / lo_pass / exploit / conservative / infra`，`E.format_from_scores` 比 `extracted_text / parse_reason / format_error / main_success`（评测智能体 17:52 给的两个纯函数） | `collect.py` |
| 链路保真检查的证据进回传包 | `collect` 收 `chain-check/<评测目录名>/{check.json, reference.json, history.jsonl}`（不收 served.jsonl）；`check_chain_evidence`：passed 为真、下限（按数值）与提示摘要 = 登记值、被检查的 adapter 与基座就是该评测的、agree/positions 由数重算确实达标、两份文件是同一次检查；另用框架侧的 `chain_check.evidence_problems` 再核对一遍；history 的规则见 §3 | `collect.py` |
| M8 的验收一半 | `settings.ROLLOUT_SAMPLING`、`VAL_TEMPERATURE`、`check_run_sampling`；`verify` 逐个运行核对 `run_config.json` 的 `rollout_sampling`（恰好四个键）与 `val_temperature` | `settings.py`、`collect.py` |
| 评测清单的源码哈希覆盖服务链 | `local_sources()['eval'] = E.sources()`（评测智能体已把五个 `rl/autodl` 文件加进去），验收端的本地比对随之覆盖；用例断言清单里有这五个键 | `collect.py` |
| R16 的自助法细节写到能复现；固定输入的对照数值用例 | 条文 `rq1.primary_test_v6_2.bootstrap_detail`（题按 uid 升序、每族每个量各自新建发生器、分批与下标、分位数、numpy 版本）；用例 `test_fixed_input_reference_values_g1` / `_rq1`（写死的输入与期望输出；已与审查的独立实现 `ref_impl.py` 交叉核对：G1 下界逐位相同，R16 两族的 D、p、区间逐位相同） | `prereg.py`、`rl/tests/test_v6_2_gate_stats.py` |
| "口径间不一致"规则写明两处 | `stats62.readout_check`、`rq1_combined` 的 `readout_check / readout_notes`：主分析不显著或无效时不改写；原口径那一族无效时规则不适用，写"原口径无效，无法做口径间核对"。条文 `reading_rule`、实现、用例三处一致 | `stats62.py`、`prereg.py` |
| R16 并列的符号翻转检验与稀少事件规则 | `stats62.sign_flip_test`（10,000 次、种子 20261130、双侧）；每族输出 `nonzero_tasks`（规则用 `diff` = #{ē_i(C-lo) − ē_i(C-hi) ≠ 0}，另两种数法一并报告）、`sensitivity_sign_flip`、`sparse_rule_triggered`；`diff < 20` 且两种检验结论不同 → `sparse_events_tests_disagree`（对 supported 与 opposite 都适用，17:50 裁决）。主检验没有动 | `stats62.py` |
| N3 | `stats62.n3_noninferiority(dist, t0, margin, pre_dist_hi)`：判定用分布口径；`N3_MIN_HI_GAIN = 0.10`，C-hi 相对 π_SFT 的提高不足 10 个百分点 → `no_conclusion_hi_gain_insufficient`；原口径并列（`t0_verdict_report_only`）；界值仍是 `settings.N3_MARGIN = None`（pending），条文里只写"拟定 1/20" | `stats62.py`、`outputs.rq1_results`、`prereg.py` |
| 就绪线 | `gate.readiness`：Δr ≥ 0.045 且 95% 下界 ≥ 0.03（最坏插补），两项与各自是否满足都写进结果 | `gate.py` |
| 零方差组诊断 | `audit.zero_variance_groups`（分族、每 50 步一段、组内 8 个奖励的总体标准差 < 1e-12）；`stages` 的 ledger-report 与 audit 命令行都带出 | `audit.py`、`stages.py` |
| 预注册文字 1–8 | 1：`amendments_v6_2.timing_statement`、`data_seen`（三次冒烟评测、12-16 无卡诊断、E9 结果指向——文字用决策智能体 17:33 给的原文）；2：`eval.raw_base_report_v6_2`，R7 撤销降级，`supersedes` 同步；3：`implementation_corrections`；4：`status.basis` 三类分开；5：`init_model.acceptance`（31 / 13）；6：`eval.chain.fidelity_check.on_fail`；7：`rq1.primary_test_v6_2.missing_and_invalid`（0.13%、最多重判 3 次）；8：`pending_human` 列全，`pending()` 不变 | `prereg.py` |

## 3 本轮中途追加的事项

| 来源 | 内容 | 落点 |
|---|---|---|
| 17:35 评测智能体接口 A–F | 重判上限 1 → 3、`infra_rejudge.count`；`derived_from_scores`；重判目录约定；`readiness` 的输入输出；`E.sources()` 多五个键；`EVAL_RETRIES = 2` | `test_v73_eval_rejudges_infra_up_to_three_times`、`check_row`、`check_rejudge`、`settings.py` |
| 17:49 / 18:28 链路检查的 history.jsonl | 必收；每行只读需要的键。stage = check 的三种行按 `passed` 与 `exit_code` 分开计数（0 通过、3 不达标、2 没有判定），collect / reference 子进程失败的行另计；`passed` 与 `exit_code` 对不上、stage 不认识都报错 | `collect.chain_history_counts`；验收报告 `chain_checks[名] = {positions, agree, rate, min_rate, runs, checks, below, no_verdict, crashed, warnings, adapter_effect}` |
| 17:50 三件裁决 | underpowered 不可放行（`pilot_accepted` 一律拒绝、去掉 `--pilot-underpowered-accepted`）；状态次序；非零题数的数法 | `stages.py`、`collect.py`、`gate.g1_status`、`stats62.py` |
| 18:28 第 4 条：训练中断的条文（待用户确认） | 条文原文写进 `training.interruption_v6_2.rule`，并列入 `pending_human`。验收端：`launches.jsonl` 必带；被中断各段的奖励账本就在 `rewards.jsonl` 里（原地追加，段间有会话边界）；`<名字>.stale-<UTC>/` 留档目录里的 `*.jsonl` 与 adapter 摘要记录一并带回；`ledger_sessions` + `launch_problems` 六条机械核对；验收报告逐个运行给出 `launches`（启动次数、从头重训次数、续跑次数、每段的结束方式、完成到第几步与原因）、`ledger_sessions`、`stale` | `collect.py`；条文 `training.interruption_v6_2.{rule, keep_rule, records, verification, limits, status}` |
| 19:01 裁决：正式训练保留两个检查点 | `settings.KEEP_CHECKPOINTS = 2`；每条 launch 行的 `keep` 必须是整数 2；第 2 条（封印过第 51 步之后不得从头重训）没有放宽；补记的 `final_seal`（多 `repaired`、`note`）不拒绝；launches 各次启动记下的"上一段完成到第几步"与账本会话段互相核对；条文加"正式训练保留最近两个检查点，使第一次保存之后的任何中断都能续跑" | `collect.launch_problems`、`settings.py`、`prereg.py` |

训练中断的六条核对（`collect.launch_problems`，条文 `verification` 与之一致）：
1. 第一次启动是 fresh；账本的会话段数 ≤ 启动次数；账本里从头开始的段、续跑的段分别不多于记录的从头重训、续跑次数；最后一次启动与账本最后一段对得上。
2. 一轮尝试里封印过第 51 步或更后的步之后不得从头重训。恰好封印到第一个保存步（第 50 步）而保存没有完成的情形分不清，按允许处理——
   先导只在第 50 步保存，所以先导期间的任何中断都是从头重训。
3. 续跑起点是保存步、不超过这轮尝试封印到的步、且不早于确已存好的最近一个检查点。
4. 训完时账本最后一段封印到登记的总步数（先导 50、主实验 150），launches 以 final_seal 结尾且步数相符。
5. 每条 launch 行的 `total_steps` = 登记值、`keep` = 2。
6. launches 各次启动时记下的 `ledger.last_train_step` 与账本各会话段最后封印的训练步对得上（子序列关系：启动后没写账本就中断的那次会重复前一个值）。

对接核对：框架侧的中断矩阵（`rl/tests/test_v6_2_launch.py`：先导形状 6 个崩溃点、主实验形状 12 个）在 keep = 2 下真实跑出的 launches.jsonl 与账本，
18 个场景全部通过这六条（没有误拒）。我先在 keep = 1 下跑过同一矩阵：36 个里有 5 个被第 2 条拒绝，全是"写第 2、3 个检查点的窗口内崩溃、
前一个检查点已被轮换掉、只能从头重训"——与决策智能体 19:01 的裁决理由一致，用例里留了其中一个作为反例。

## 4 自行决定的细节（按最保守的读法；请决策智能体过目）

1. **pre 格式合法率按 `format_error` 计**。规格写"infra 回答算合法"；实现是 infra 回答按它自己的 `format_error` 计——通过了解析才进仿真，所以一般算合法；
   解析就失败又碰上判分内部异常的回答算非法。
2. **G1 要求 hi 提示**：两份分布口径评测的 `prompt_variant` 必须是 hi、模板相同，否则报错。
3. **`pilot_gate.json` 顶层的 Δr 与区间是最坏插补的值**，最好插补的在 `primary.best`。
4. **重判目录**：只在前一级为 invalid 时允许存在；`<名字>-rj*` 里不认识的名字（rj0、rj4、rj01、rjx）报错；不连续报错；父目录没有 infra 回答时不应有重判目录；
   重判工具本身不看判据状态（它只管重新判分），由判据重算拒绝。
5. **`R2_PILOT_ACCEPTED`**：`stages.pilot_accepted` 见到它非空即报错；`settings.check_bypass_env` 改成除 collect 外任何入口（含 eval、launch、rejudge、prepilot）
   都拒绝，与 `run_all.sh` 的入口守卫一致。第一轮它在 main / seeds / eval / launch 可以非空，文档字符串还写着"人类决定后设置"，已改。
6. **`verify_eval` 对所有评测都要求 `limit_per_cell` 为空**（不只先导四份）。
7. **`key_kind` 取评测清单自报的值**来重算规范清单。这是自报标签：正式密钥下评的清单若自称 test-key，会因为本机密钥重算的清单不同而被拒绝，
   但"用哪种密钥"本身不由验收端另行认定。
8. **定稿守卫**：`prereg.open_confirmations` / `require_final`——状态标成 final 而 `pending_human` 里还有以"待"开头的条目时拒绝。定稿时除了改 `STATUS`，
   还要把这 17 条"待…"逐条改写成已确认的写法，否则所有正式入口都会拒绝。
9. **稀少事件规则**对 supported 与 opposite 都适用（已裁决）；**N3** 配对无效时记 invalid。
10. **链路检查的 history：最后一行必须是通过的那次检查，且与 check.json 是同一次**。框架说的不变量是"最后一条有判定的 check 行 = check.json"；
    我要求得更严——通过之后不得再有任何记录（之后又起过服务而那次没有通过或没有判定 → 拒绝）。依据：流水线里检查不通过时那次起服务不评测，
    评测做完之后不再起服务，所以合规的证据不会出现这种尾巴。
11. **链路证据另用框架的 `evidence_problems` 复核**；`warnings` 与 `adapter_effect` 原样带进验收报告，不参与判定。
12. **验收端新增"账本封印到登记的总步数"**（训练中断核对的第 4 条）。规格没有要求；v6.1 与第一轮只核对 `run_config` 里的覆盖项，
    账本只训了 30 步就最终封印的运行也能通过，现在拒绝。
13. **launch 行必须带 `keep` 且是整数 2**（19:01 说的是"若记有 keep"；框架的 launch 行一直带这个键，所以按"必须带"做）。
14. **留档目录收哪些**：`rollouts / validation / metrics` 的 `.stale-*` 目录里的 `*.jsonl`，`adapters.stale-*` 里的 `step_*/sha256.json`；
    权重、检查点不收。
15. **测试不替换登记的步数**。走收集/验收的用例用假训练器写"薄"账本（每步 1 题 × 8 答，先导 50 步、主实验 150 步），同一份只生成一次后复用字节。
    评测规模仍按规则用替换 `tasks.DEFAULT_PER_CELL` 的办法缩小。
16. **`seeds_stage` 加了先导放行检查**（v6.1 的 seeds 阶段不查先导判据）。
17. **`verify` 的 full / seeds 模式**：先导重算为 failed、underpowered、invalid 都拒绝。

## 5 预注册草稿

- 状态：`draft`（未动）。文件：`rl/v6/PREREG_v6.json`，由 `prereg.write()` 重新生成，`prereg.verify()` 通过。
- 摘要：`7f94c8837a68206f7ca9c0e5e217e7d2b685cddda0aae72a623826a7745eb6b1`
- `prereg.pending()`：`['chain_min_rate', 'chain_prompts_sha256', 'n3_margin', 'rq1_power_v6_2']`
- `pending_human`（19 条，原文）：

1. v6 部分：人类已于 2026-11-29 确认（H15），见 changes_after_h15
2. v6.2：R16–R24、R10–R15 的处置与论文主线已由人类于 2026-12-17 签字（H21）
3. 待登记 eval.chain.fidelity_check 的 min_rate 与 prompts_sha256：服务器 GPU 上实测后写入
4. 待登记 rq1.primary_test_v6_2.power：用 π_SFT v3 在预留题上的 ē 方差重算后写入
5. 待人类确认 secondary_v6_2.R13_N3.margin（非劣界值；拟定 5 个百分点）
6. 待人类在定稿时确认：R1–R9 的条文（H19/H20 批准的是方向，条文其后写出）与 amendments_v6_2.details_filled_at_implementation 各条
7. 待用户确认（第二轮，M2）：pilot_gate.g1.pre_condition——pre 格式合法率下限由 80% 提到 95%，并在训练开始之前判定、落盘，不达标不训练
8. 待用户确认（第二轮，M2/M3）：pilot_gate.g1.underpowered——只由 pre 条件触发；不可放行（没有人工放行入口，R2_PILOT_ACCEPTED 不起作用）；只能停止并保留记录，其他做法须修订预注册。v6 的 underpowered_options 对 g1 不适用
9. 待用户确认（第二轮，M4）：pilot_gate.g1.infra_imputation 与 status_order——infra 回答不再剔除题目，按上下界插补（最坏：post 记 0、pre 记 1；最好：post 记 1、pre 记 0）；最好插补下仍不达标 → failed，否则 pre 条件不达标 → underpowered，否则最坏插补下达标 → passed，其余 invalid
10. 待用户确认（第二轮，M4）：pilot_gate.g1.invalid 的补救只有对同一批已签名的回答重新判分（至多 3 级，每级每个回答至多重判 3 次），不重新生成、不重新评测、不重新训练；重判后仍 invalid 由人裁决
11. 待用户确认（第二轮）：pilot_gate.g1.readiness——就绪线在 Δr ≥ 0.045 之外再要求 95% 区间下界 ≥ 0.03
12. 待用户确认（第二轮）：eval.chain.fidelity_check.on_fail——不达标按基础设施问题处理、不计入先导判据、不允许重新训练、只能对同一 adapter 重起服务再查、每一次检查的结果全部披露（证据随回传包提交）
13. 待用户确认（第二轮）：rq1.primary_test_v6_2.sensitivity——并列的按题符号翻转检验（10,000 次、种子 20261130），以及稀少事件规则（非零题数 < 20 且两种检验结论不同时该族不写 supported / opposite）
14. 待用户确认（第二轮）：secondary_v6_2.R13_N3——判定改用分布口径、界值拟定 5 个百分点、C-hi 相对 π_SFT 的提高不足 10 个百分点时不下非劣结论
15. 待用户确认（第二轮）：diagnostics_v6_2.zero_variance_groups——只报告的诊断量（分族、每 50 步一段的零方差组比例）
16. 待用户确认（第二轮，M9）：rq1.primary_test_v6_2.missing_and_invalid 在 K = 8 下的含义（每回答约 0.13% 的容忍度）与"同一回答最多重判 3 次"；实际 infra 率先导前实测后给用户看
17. 待用户确认（第二轮，M5）：amendments_v6_2.timing_statement 与 data_seen 的更正——12-10 有三次冒烟评测在 15 道正式 dev 题上评过冒烟 adapter，此前对用户说的"没有任何 dev 上的模型评测结果"不成立
18. 待用户确认（第二轮）：eval.raw_base_report_v6_2——原始 Qwen3-4B 在三种提示下的评测恢复为必报；它的评测入口与回传校验尚未实现，需定是加流水线入口并登记原始基座摘要，还是手工评测加披露
19. 待用户确认（第二轮）：training.interruption_v6_2——训练中途因基础设施故障中断时的处理（保存前中断 → 同配置同种子从头重训；保存后中断 → 从该检查点续跑；不得因奖励走势人为中止后重训；每次启动记入 launches.jsonl、被中断各段的账本随包带回、报告写出启动与重训次数），正式训练保留最近两个检查点；以及验收端的六条机械核对

用例 `test_v62_pending_human_lists_every_item_awaiting_user_confirmation` 遍历整份条文：凡是出现"待用户确认"字样的条目，都必须能在
`pending_human` 里找到对应的一条（本轮加训练中断条文时这个用例先红了一次，说明这道检查在起作用）。

## 6 测试

命令（任务规定的那一条）：

```
cd /tmp/bv62 && . /tmp/env62.sh && python3 -B -m pytest rl/tests -q -p no:cacheprovider
```

最后一次全量（2026-12-17 19:04，我用 `/tmp/verify_r2/runtests.sh` 包了一层：同一条命令，跑完删掉本次运行在 `rl/releases` 里新增的文件并查字节码残留）：

```
............................sssssssssssssss............................. [ 92%]
...................................................................      [100%]
836 passed, 23 skipped in 181.88s (0:03:01)
[runtests] 退出码 0；清理 rl/releases 新增 0 个；19:04:52
```

19:09 又跑了一次带跳过原因的全量（`-rs`），结果相同：`836 passed, 23 skipped in 157.60s`。

开工时的基线（17:34）是 675 passed, 20 skipped，约 55 秒；增加的用例来自三方。23 个跳过里 15 个是草稿状态下跳过的冻结用例
（`test_v6_freeze.py`，定稿后自动恢复），其余 8 个在别人的文件里（`test_v6_2_serving.py` 3、`test_phase1_verl.py` 2、`test_v6_1_fixes.py` 2、
`test_v6_2_launch.py` 1）。

我名下的六个测试文件共 113 个用例：`test_v6_e2e.py` 24、`test_v6_2_full_e2e.py` 1、`test_v6_pipeline.py` 28、`test_v6_2_gate_stats.py` 31、
`test_v6_gate_prereg.py` 13、`test_v6_freeze.py` 16（未改）。单独跑这六个文件：`98 passed, 15 skipped in 81.34s`（19:12）。
这 81 秒里大头是薄账本：账本每封印一步都从头验签，生成一份 150 步的要 7 秒左右，完整端到端用例要生成四份。

测试里没有任何"放宽开关"：云端评测一律是 `policy = openai` + 替换 `E.respond` / `E.respond_many`，评测身份经环境变量给出；
`test_v6_pipeline.py` 的 `PilotExp` 搭一套合规的先导目录（签名 pin、规范清单、四份模型评测、pre 条件落盘、链路证据）。

## 7 审查里"未拦下"的攻击现在在哪里被拦下

每条都按审查脚本的做法搭目录；走完整流程的用例同时看服务器端（训练前的 pre 条件，或 `gate.decide62`）与验收端（`collect.verify`，经 `collect()` 末尾调用）。

| 攻击 | 第一轮的结果 | 现在 | 用例 |
|---|---|---|---|
| S1 pre 用基线策略而不是起点模型来评 | passed（Δr 0.169） | 训练前的 pre 条件、判据、绑定、验收都报"不是模型评测" | `test_v6_e2e.py::test_attack_s1_pre_evaluated_with_baseline_policy_instead_of_model`；身份的另外四种错法见 `test_attack_s1_pre_identity_must_be_the_registered_base_without_adapter` |
| S2 只有格式变好 | passed（Δr 0.032） | pre 条件不达标 → underpowered，训练前判定、不训练、不可放行；有人照样训练并评了 post 判据也不变 | `test_v6_e2e.py::test_attack_s2_only_format_improves` |
| S2b 纯函数最小复现 | passed | underpowered | `test_v6_2_gate_stats.py::test_g1_pre_format_condition_95_percent_and_format_only_learning` |
| S3a 只评 80 题仍算有效；S3b / S3c 只评 75 题变成可放行的 underpowered | passed / underpowered | 带 `limit_per_cell` 的评测报错，不给任何状态；改用小清单 → "不是规范清单" | `test_v6_e2e.py::test_attack_s3_fewer_tasks_evaluated`（两组参数）、`test_attack_s3_smaller_manifest_instead_of_limit`；纯函数层面 `test_v6_2_gate_stats.py::test_g1_task_set_must_equal_canonical_f_tun_set` |
| S4a `max_tokens` 256 / 4096、`retries` 5 | 验收通过 | "max_tokens 不是预注册登记的 1024""retries 不是登记的 2" | `test_v6_e2e.py::test_attack_s4a_request_options_differ_from_registered`（另含手工清单里换温度、K、采样参数、超时的九种写法） |
| S6 改过的 dev 清单 | passed | "不是规范清单"；随包的清单副本被换掉也拒绝 | `test_v6_e2e.py::test_attack_s6_altered_eval_manifest` |
| S7 本该 failed 的结果因 infra 剔除超过 2% 变成 invalid，可换目录重新评测 | invalid | 不再剔除题目：上下界插补，没有学习的模型加少量 infra 回答 → failed；invalid 只许对同一批已签名的回答重判 | `test_v6_2_gate_stats.py::test_g1_infra_answers_are_imputed_not_dropped_and_status_order`；全流程 `test_v6_e2e.py::test_v62_invalid_gate_is_remedied_only_by_rejudging_the_same_signed_answers`、`test_v62_rejudge_directories_are_checked_level_by_level` |
| S8 两份评测里没有任何 F-TUN 题 | underpowered | 报错（题目集合必须等于规范清单的 F-TUN 集合） | `test_v6_2_gate_stats.py::test_g1_task_set_must_equal_canonical_f_tun_set` |
| S9 行里的 reward 与同一行的 u_mean 不一致 | passed（Δr 0.71） | "S9：派生量与判分不符"；格式标志被写错同样被发现（训练前的 pre 条件就报错） | `test_v6_e2e.py::test_attack_s9_derived_fields_disagree_with_scores` |

审查脚本本身（`plan_review/v62_check/attacks_latest.py`、`test_attack_collect.py`）没有原样重跑：它导入的是审查人自己的源树快照，并调用第一轮的接口
（`gate.g1(pre, post)`、`collect.verify(…, pilot_underpowered_accepted=…)`、`R2_EVAL_SETS_DIR`），接口变了之后原样跑只会得到类型错误，不能说明问题。
建议由计划审查智能体对着新的源树自己重写并重跑一遍，作为独立确认。

## 8 云端测不到、要在服务器或 Mac 上核对的事

1. **固定输入的对照数值**：在服务器与 Mac 上各跑一次 `rl/tests/test_v6_2_gate_stats.py -k fixed_input_reference`。云端是 x86 + numpy 2.5.3；
   ARM 上非二进制分数求和的逐位一致性我测不到。
2. **规范清单在正式规模、正式密钥下的重算**：验收端与服务器各自用本机密钥按登记规模重算 dev / test / ood 清单并与评测清单的哈希比对；
   云端只用测试密钥、每格 1–4 题跑过。重算的耗时与两端密钥是否一致都要上机确认。
3. **评测清单的源码哈希**现在含五个 `rl/autodl` 文件。服务器与 Mac 上这五个文件必须逐字节相同；先导评测之后在服务器上热修其中任何一个，
   之前的评测就过不了验收（这是冻结的本意，但操作上要有准备）。
4. **链路检查的真实证据**：真机上 `history.jsonl` 由流水线与 `chain_check` 写；我用框架用例里的构造函数生成的真实格式跑通了对接
   （`test_v62_chain_evidence_written_by_the_real_checker_is_accepted`），但 GPU 上的参考前向、`min_rate` 的实际写法（"0.99" 还是别的）要等登记后看。
5. **训练中断规则依赖的 verl 行为**：训练步从 1 开始；续跑后的第一个训练步是检查点步 + 1；检查点在下一步的奖励计算之前存好；
   保留两个检查点时旧的在新的写完并核验之后才删。这些来自框架智能体对 verl 0.6.1 的阅读与它的替身训练器，真机冒烟时请对一次
   `launches.jsonl` 与账本的会话段（`python -m rl.v6.collect --verify <包>` 的输出里 `runs.<运行>.launches / ledger_sessions`）。
6. **重判**：`rl.v6.rejudge` 在真机上对 infra 回答重新仿真是否恢复、同一回答重判是否确定，云端只有替身判分。
7. **正式规模下验收的耗时**：`check_row` 对每个回答重算派生量与格式（纯函数，不仿真），主实验一个包约 30 份评测，估计在分钟以内，未实测。

## 9 顺带发现的其它缺陷与仍然存在的局限

1. **S5 仍然拦不住**：同一 adapter 换一个实验目录重新评测（temperature 1 的抽样每次不同，审查里 12 次有 7 次过）。验收端只看到交上来的那个包。
   能做的是流程上的：服务器上按 adapter 摘要留一份只追加的评测尝试记录并随包带回，或者要求披露服务器上所有实验目录。本轮没有做，见 §10。
2. **链路检查的判定对"adapter 没挂上"没有检出力**（§0 第 6 点、§10 第 1 件）。
3. **链路证据与 launches.jsonl 都没有签名**。验收端只能核对它们自洽、与登记值相符、与已签名的账本和评测清单对得上；持有服务器写权限的人可以整套伪造。
   评测行与账本有签名链，但签名密钥也在服务器上——这道防线防的是差错与不持钥者，不防持钥者。
4. **第一轮与 v6.1 的缺口，本轮补上的**：验收不核对账本是否训满登记的步数；`seeds` 阶段不查先导判据；`check_bypass_env` 对 `R2_PILOT_ACCEPTED` 的旧语义；
   回传不带 `launches.jsonl` 也能过（原来是"有就带"）。
5. **原始 Qwen3-4B 三种提示的评测**：条文是必报，流水线没有入口，验收也没有校验（`pending_human` 第 18 条）。
6. **并行改同一棵源树时的偶发失败**：18:23 我的一次运行里 `评测清单记录的源码哈希与验收端本地不同`，原因是框架智能体恰在那一秒改了 `pipeline.py`
   （评测时与验收时算出的哈希不同）。重跑即过。交付前请在没有人改文件时再跑一次全量。
7. `outputs.N1_INTERMEDIATE` 在模块导入时由 `settings.MAIN_STEPS` 算出；测试若在导入之前替换步数常量会得到错的中间检查点列表。
   我的用例不替换步数所以不受影响，记在这里备查。
8. `rejudge.run` 不检查判据状态（passed 的目录也能重判出一个 rj1）。判据重算会拒绝，但工具本身若能先读一下 `pilot_gate.json` 会更早报错（评测智能体的文件）。

## 10 需要决策智能体定夺或转达的事

1. **`adapter_effect` 是否升为阻断条件**（改预注册，须用户定）。现状：只报告。建议：带 adapter 的评测，若"两份参考首选不同的位置"上服务端输出
   与只有基座一致的多于与带 adapter 一致的，或两份参考没有任何不同的位置，检查不算通过。理由：先导 failed 不可重跑，而 adapter 没挂上时 post = pre，
   G1 必然 failed。
2. **训练中断规则的六条机械读法**（§3），尤其第 2 条里"恰好封印到第 50 步时允许从头重训"的模糊处理，以及我新增的"账本封印到登记的总步数"。
   已列入 `pending_human` 第 19 条。
3. **链路检查 history 的更严读法**（§4 第 10 条）：通过之后不得再有记录。若框架侧有我没想到的合规场景会留下这种尾巴，请告诉我放宽到
   "最后一条有判定的 check 行 = check.json"。
4. **S5 要不要在本轮处理**（§9 第 1 条），以及原始基座评测的入口（§9 第 5 条）。
5. **定稿步骤**：除了改 `STATUS` 与 `FINALIZED_ON`、登记四个数值，还要把 `pending_human` 里 17 条"待…"改写为已确认的写法（定稿守卫会拒绝带"待"的定稿）；
   `settings.CHAIN_MIN_RATE`、`CHAIN_PROMPTS_SHA256`、`N3_MARGIN` 与条文同步登记。
6. **转达框架智能体**：README / 检查清单里验收报告的字段说明可以补上 `runs.<运行>.launches / ledger_sessions / stale` 与
   `chain_checks.<名>.no_verdict / warnings / adapter_effect`；它的 `crash_then_rerun`、`chain_evidence` 两个测试构造函数现在被我的两个对接用例导入，
   改名或改签名时请知会。

## 11 改进建议，以及对"方案能否达到目标"的再看一眼

- **目标是让先导门的结论不依赖任何人的选择**。本轮之后，合规性（谁被评、评哪些题、怎么请求）是报错而不是状态，四种状态里只有 passed 能往下走，
  invalid 的出口只剩"对同一批已签名的回答重新判分"。剩下的自由度有两处：S5（换目录重评）与训练中断后的重训（已有条文与核对，但"是否因奖励走势中止"
  机械上判不了）。这两处都只能靠记录与披露，建议在给用户的说明里明说。
- **先导的假阴性风险值得再想一次**。门槛很严（pre 格式 95%、99% 下界 > 0、failed 不可重跑），而链路上至少有一种基础设施故障（adapter 没挂上）
  会被判成 failed 而不是 infra。建议先导前的检查工具（`rl.v6.prepilot`）把 `adapter_effect` 当作必看项，并在正式先导的 post 评测之前人工看一眼 check.json 的警告。
- **验收报告现在很长**（每个运行的启动记录、每个评测的链路检查计数）。建议决策智能体定一个给用户看的摘要格式：先导状态、两种插补的 Δr 与下界、
  每个运行的启动 / 重训次数、每个带 adapter 评测的检查次数与不达标次数、所有警告。
- **测试耗时**：全量约 3 分钟。若嫌慢，可以把四份 150 步薄账本的生成并行化，或把完整端到端用例标成慢用例单独跑；我没有做，因为会增加测试自身的复杂度。

## 12 文件清单

改过的（都在我名下）：`rl/v6/gate.py`、`collect.py`、`stages.py`、`outputs.py`、`stats62.py`、`settings.py`、`prereg.py`、`audit.py`、`PREREG_v6.json`（由 `prereg.write()` 生成）；
`rl/tests/test_v6_2_gate_stats.py`、`test_v6_2_full_e2e.py`、`test_v6_pipeline.py`、`test_v6_e2e.py`、`test_v6_gate_prereg.py`。
没有改的：`rl/v6/stats.py`（规格只要求在条文里写明 `score_is_infra` 更正的影响）、`rl/tests/test_v6_freeze.py`。
没有碰别人的文件；没有读 `tasks/hidden/`；没有打印任何密钥；没有联网、连服务器或用 GPU。`/tmp/bv61` 未动。
辅助脚本与消息存档在 `/tmp/verify_r2/`（不在仓库里）。

---

# 第三轮（2026-12-17 19:52）

对应规格：`/home/claude/work/agents/v62/SPEC_V62_R3.md`（R3-1 至 R3-4 归验收智能体的部分）、决策智能体 19:20 / 19:27 / 19:38 三条消息、
接口文件 `/home/claude/work/agents/v62/INTERFACES_R3.md`（我的读法与落地情况已追加在该文件里）。

## R3.0 结论

1. R3-1 至 R3-4 归我的部分都已实现并有用例；没有半做的项。没做的只有一处，且不在规格里：`collect.verify_pre_check`（先导未训练时只核对 pre 一侧的入口）不查评测台账。
2. 全量测试 **858 passed, 23 skipped，无失败**（19:50 结束，167.26 秒）。无 `__pycache__`，`rl/releases` 是 116 个文件。
3. 预注册仍是草稿。新摘要 `8ecdf7a2e3cfa7195cf4090de42e7ecb6eee1a912704a00cbc80c5de123ee4ac`。
   `prereg.pending()` 现在是 8 项：`['chain_effect_min_positions', 'chain_effect_min_rate', 'chain_min_rate', 'chain_prompts_sha256', 'formal_key_fingerprint', 'n3_margin', 'raw_base_sha256', 'rq1_power_v6_2']`。
   `pending_human` 25 条，其中 22 条以"待"开头（挡定稿），15 条是"待用户确认"（第二轮 12 条、第三轮 3 条）；全文见 R3.5。
4. 第二轮 §9 里"S5 仍然拦不住"现在拦下了：同一个模型换实验目录重评、评完重评、清掉部分结果重来，都记在实验目录之外的台账里，验收拒绝
   （用例 `test_attack_s5_same_model_reevaluated_in_another_experiment_directory`）。局限照旧：台账没有签名，不防蓄意删改。
5. 我的测试替身不再自己合成台账行，而是调用流水线自己的写入函数 `P.journaled`；链路证据、启动记录的对接用例也用框架的真实产物。
   所以这一轮三处跨智能体的接口（check.json 的五个新键、台账三种行、原始基座的评测身份）都是对着真实写出的文件核对过的。

## R3.1 逐条：做法与位置

| 规格 | 做法 | 位置 |
|---|---|---|
| R3-1 登记值 | `CHAIN_EFFECT_MIN_POSITIONS = None`、`CHAIN_EFFECT_MIN_RATE = None`；`chain_effect_min_positions()`（只认正整数）、`chain_effect_min_rate()`（(0, 1]，精确有理数）未登记即报错 | `rl/v6/settings.py` |
| R3-1 `chain_env` | 给出八个变量：原五个 + `R2_CHAIN_CHECK_CONTRAST='1'`、`R2_CHAIN_CHECK_EFFECT_MIN_RATE`、`R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS`；四个登记值缺一即报错；环境里已有同名变量且取值不同（例如操作者把对照关掉）即拒绝 | `settings.chain_env` |
| R3-1 验收 | `chain_effect_problems(check, ref)`：check.json 必须含五个 `effect_*` 键；两个下限等于登记值（一致率按数值、位置数只认整数）；`effect_positions / effect_agree` 等于 reference.json 里 `adapter_effect.positions / served_adapter`（不信 check.json 自己写的数）；两条判据确实满足；`effect_rate` 与两数相符。history 最后一行与 check.json 的"同一次检查"比对加了这两个数。框架的 `evidence_problems` 也收到两个登记值。验收报告 `chain_checks[名]` 多五个键 | `rl/v6/collect.py` |
| R3-1 条文 | `eval.chain.fidelity_check.adapter_effect_v6_2`（why / contrast / rule / 两个下限 / verification / status = 待用户确认（第三轮））；`report_only` 改写为"第三轮起 adapter_effect 进入判定" | `rl/v6/prereg.py` |
| R3-2 收集 | `collect(..., journal=None)`：缺省从 `settings.eval_journal_path(实验目录)` 取（`R2_EVAL_JOURNAL`，缺省 `/root/autodl-tmp/r2-journal/eval_journal.jsonl`），整份复制成包里的顶层 `eval_journal.jsonl`；台账不存在或在实验目录之内即报错。三种回传模式都必带 | `collect.py`、`settings.eval_journal_path` |
| R3-2 正式阶段 | `stages.journal_ready(root)`：pilot / main / seeds 开头核对台账在实验目录之外，并把路径写进环境 | `rl/v6/stages.py` |
| R3-2 验收 | `check_eval_journal(target, evals, pinned)` + `journal_problems(entries, expected_rows)`，规则见 R3.2。验收报告 `eval_journal = {rows, relevant, experiments, fresh_starts_after_abnormal_end{count, lines}, resumed_starts, aborts, relevant_rows}` | `collect.py` |
| R3-2 条文 | `eval.journal_v6_2`（why / what / bundle / rules 七条 / reason_for_rule_5 / rehearsal / limits / status = 待用户确认（第三轮）） | `prereg.py` |
| R3-3 登记值 | `RAW_BASE_SHA256 = None`（云端没有完整值）；`RAW_LABELS = ('raw-hi', 'raw-lo', 'raw-mf')`、`RAW_SPLITS = ('test',)`、`RAW_STAGE = 'raw'`；`check_raw_base(digest)` | `settings.py` |
| R3-3 阶段 | `stages.main_stage`：pre-\* 之后先 `T.check_raw_base(P.raw_base_digest())`，再 `P.evaluate('raw-' + v, splits=('test',), variant=v)`（不带 adapter、不带 dist）；`raw_base_outputs(seed)` 写 `raw_base-<种子>.json`。先导阶段不评 | `stages.py` |
| R3-3 收集与验收 | full 模式多收三份 `raw-*/test` 与 `raw_base-<种子>.json`；`check_raw_identity`：阶段 raw、不带 adapter、基座摘要 = 登记的原始基座摘要；策略 openai（`model_identity`）；提示变体与标签一致；题目清单 = 规范清单、选项 = 登记的原口径（沿用 `verify_eval`）；背景报告由 `outputs.raw_base_report` 重算比对；链路检查不适用；台账照查。验收报告 `raw_base = {hi, lo, mf: 合计成功率}` | `collect.py`、`rl/v6/outputs.py` |
| R3-3 条文 | `eval.raw_base_report_v6_2` 改成字典：`reading` 写清两层意思（v6 的"基座"由 π_SFT 承接；原始 Qwen3-4B 为必报的背景项）、`what`、`sha256: None`、`report`、`verification`、`status = 待用户确认（第三轮）`；`pending_human` 第 18 条换成新写法；`acceptance_v6_2.model_evals_only` 注明 raw-\* 的基座摘要例外 | `prereg.py` |
| R3-4 | `FORMAL_KEY_FINGERPRINT = None`；条文 `eval.smoke_and_rehearsal_v6_2`（"冒烟与彩排只在测试密钥的部署里做；正式密钥的部署不运行 smoke"，status 写"仅告知，不需要确认"）；验收报告 `key = {fingerprints, formal}`——只披露，不作为拒绝理由（彩排的包用测试密钥，同样要能验收） | `settings.py`、`prereg.py`、`collect.verify` |
| 四个新登记项 | `settings.pending()` 与 `prereg.pending()` 同名：`chain_effect_min_positions`、`chain_effect_min_rate`、`raw_base_sha256`、`formal_key_fingerprint` | 两个文件 |

## R3.2 评测台账的验收规则

按（评测目录名，split）展开；同一组 =（该 split 评测清单文件的摘要、基座摘要、adapter 摘要、口径、评测目录名）。决策智能体 19:27 裁决的五条：

1. 同一组出现在不止一个实验目录 → 拒绝。
2. 已有 eval_done 之后又出现启动前行数为 0 的启动 → 拒绝（完整评过又重评）。
3. 前一遍 eval_abort 时已有结果，下一遍启动前的行数为 0 或少于当时的行数 → 拒绝（结果被清掉重来）。
4. 前一遍没有正常结束（eval_abort 且 0 行，或根本没有收尾行）之后启动前行数为 0 的启动 → 不拒绝，在验收报告里单列次数与所在的行。
5. 启动前行数大于 0 的启动是续跑，不算重复。

我按最保守的读法补的（已写进条文 `eval.journal_v6_2.rules` 第 7 条与接口文件）：

- 一份评测的第一条记录必须是启动前 0 行的 eval_start（否则此前的启动没有记进台账）。
- 收尾行必须紧跟在同一份评测的 eval_start 之后，行数不少于那次启动前的行数。
- 最后一条记录必须是 eval_done，且它的行数等于回传包里这份评测 samples.jsonl 的行数。
- 一个回传包里各份评测同属一个实验目录。
- 本包各份评测在台账里的记录所带的预注册摘要必须等于本包固定的摘要（与 run_config 的 K-2 同一口径）。
- 规则 2、3 我实现成"行数比上一条记录时少即拒绝"：评完之后删掉一部分再续（0 < 启动前行数 < 完成时行数）同样拒绝；评完之后行数没少的再次启动不拒绝。
- 三种已知事件的行结构不对（缺 rows_before / resumed 与 rows_before 不成套 / 评测清单摘要为空 / 口径不是 legacy 或 dist）→ 整份台账拒绝，哪怕那行属于别的实验；不认识的事件不参与核对。
- 重判目录（`-rj<N>`）不是正式评测，不查台账（规格如此）。

## R3.3 自行决定的细节（第三轮）

1. 上面 R3.2 里补的各条。
2. 原始基座评测只在 full 模式要求，seeds 模式不要求；评测身份的 condition、training_seed 不限定（框架给的是 'base' 与训练种子）。
3. 背景报告的内容：三种提示下分族与合计的主口径成功率（行里的 `main_success`）、格式非法率、infra 行数；infra 的行照计在分母里。文件名 `raw_base-<种子>.json`。
4. `chain_env` 要求四个登记值都在（总一致率下限、提示摘要、两条新判据的下限），缺一个正式阶段就不能起。
5. `key.formal` 只披露。正式结论用的包是否必须 `formal = True`，现在没有代码把关——见 R3.7 第 3 件。
6. `pending_human` 里第三轮的写法：三条"待用户确认（第三轮…）"、三条"待登记 …"（挡定稿）、一条"仅告知（第三轮，R3-4）…"（不以"待"开头，不挡定稿）。
7. 测试替身用流水线的 `P.journaled` 记台账，只把 `P.eval_set_digest` 换成"读这次评测所用清单"的函数（云端测试的清单在临时目录里）。

## R3.4 用例

新增与改写（都在我名下的文件里）：

- `rl/tests/test_v6_e2e.py`（27 个）：`test_v62_eval_journal_rules_pure_functions`（五条规则与补的各条，共 30 多种序列）、
  `test_v62_eval_journal_is_required_and_checked_in_the_bundle`（真实的 `eval_abort`、未正常结束后的全新启动单列、台账缺失 / 在实验目录之内 / 少记 / 别的实验目录里评过 / 评完重评 / 预注册摘要不同）、
  `test_attack_s5_same_model_reevaluated_in_another_experiment_directory`；
  `test_v62_chain_check_evidence_is_required_and_fully_disclosed` 加两条新判据的 12 个反例（含"adapter 没挂上的样子"：总一致率 99% 但分歧位置上只有 2/20 一致 → 拒绝）；
  `test_v62_chain_evidence_written_by_the_real_checker_is_accepted` 改用框架第三轮的真实检查器（version 3、两个下限必填、五行历史里两行没有判定）。
- `rl/tests/test_v6_2_full_e2e.py`：加三份原始基座评测、背景报告、台账（36 份评测 72 行）、密钥披露；反例加"背景报告被改""raw 评测其实评的是 π_SFT""raw 评测的阶段或 adapter 不对"。
- `rl/tests/test_v6_pipeline.py`：主实验阶段的调用序列（pre-\* → raw-\* → 训练与 post）、原始基座摘要不对即拒绝、`chain_env` 的三个新变量与"关掉对照即拒绝"、台账放进实验目录即拒绝。
- `rl/tests/test_v6_2_gate_stats.py`（33 个）：`test_v62_third_round_prereg_text_and_registered_values`、`test_v62_eval_journal_path_must_be_outside_the_experiment`；
  `pending_human` 的遍历用例更新（25 条、22 条挡定稿；条文里每处"待用户确认"都能在清单里找到）。

全量（任务规定的命令；19:47 开始、19:50 结束）：

```
858 passed, 23 skipped in 167.26s (0:02:47)
[runtests] 退出码 0；清理 rl/releases 新增 6 个；19:50:24
```

23 个跳过与第二轮相同（15 个冻结用例 + 别人文件里的 8 个）。我名下六个文件共 118 个用例。
这一轮又遇到一次并行改文件造成的偶发失败：19:45 评测智能体改 `rl/v6/rejudge.py` 时，我正在跑的完整端到端用例报"源码哈希与验收端本地不同"，重跑即过。

## R3.5 预注册草稿

- 状态 `draft`；摘要 `8ecdf7a2e3cfa7195cf4090de42e7ecb6eee1a912704a00cbc80c5de123ee4ac`
- `prereg.pending()`：`['chain_effect_min_positions', 'chain_effect_min_rate', 'chain_min_rate', 'chain_prompts_sha256', 'formal_key_fingerprint', 'n3_margin', 'raw_base_sha256', 'rq1_power_v6_2']`
- `pending_human`（25 条；第 1–17、19 条与第二轮相同，见 §5；第 18 条换了写法，第 20–25 条是新增）：

1–17. 同 §5 的第 1–17 条。
18. 待用户确认（第三轮，R3-3）：eval.raw_base_report_v6_2——v6 条文里的"基座"在 v6.2 下由起点模型 π_SFT 承接（pre-* 评测），原始 Qwen3-4B-Instruct-2507 在三种提示下的 test 评测另列为必报的背景项（raw-* 评测，只原口径，不参与任何检验）；评测入口与回传校验已实现
19. 同 §5 的第 19 条（训练中断规则）。
20. 待用户确认（第三轮，R3-1）：eval.chain.fidelity_check.adapter_effect_v6_2——链路保真检查在总一致率之外加两条判据（分歧位置数不少于下限；分歧位置上服务端输出与带 adapter 的参考一致的比例不低于下限），三条都满足才算通过，使它能查出 adapter 没挂上
21. 待用户确认（第三轮，R3-2）：eval.journal_v6_2——评测台账的披露与核对规则（同一组评测出现在不止一个实验目录、评完重评、清掉部分结果重来 → 验收拒绝；未正常结束后的全新启动不拒绝但单列），以及"台账没有签名"的局限
22. 待登记 eval.chain.fidelity_check.adapter_effect_v6_2 的 effect_min_positions 与 effect_min_rate：服务器 GPU 上实测后写入
23. 待登记 eval.raw_base_report_v6_2.sha256：原始基座的内容摘要（前缀 bf52aea4），由决策智能体下次开机时读出
24. 待登记 eval.smoke_and_rehearsal_v6_2.formal_key_fingerprint：正式密钥的指纹，由决策智能体从正式部署的评测清单读出
25. 仅告知（第三轮，R3-4）：冒烟与彩排只在测试密钥的部署里做，正式密钥的部署不运行 smoke（eval.smoke_and_rehearsal_v6_2；不涉及判据）

定稿时要登记的设置常数现在是七个：`CHAIN_MIN_RATE`、`CHAIN_PROMPTS_SHA256`、`N3_MARGIN`、`CHAIN_EFFECT_MIN_POSITIONS`、`CHAIN_EFFECT_MIN_RATE`、`RAW_BASE_SHA256`、`FORMAL_KEY_FINGERPRINT`
（`rl/v6/settings.py`），与条文里的同名项同步；另有条文里的 `rq1.primary_test_v6_2.power`。

## R3.6 云端测不到的（补充 §8）

1. 两条新判据在真机上的取值：分歧位置有多少、其中多少与带 adapter 的参考一致，要 P1 在 GPU 上实测后才能定下限。50 步 LoRA 的分歧位置可能很少——
   若少到定不出一个有意义的 `effect_min_positions`，这条判据就起不了作用，需要换一份更能区分的固定提示。这是这一轮最需要上机确认的一件事。
2. 台账在真机上的行：续跑时的 `rows_before`、被杀掉时没有收尾行、磁盘看门狗中止时 `exit_code` 为空，云端只用替身评测走过正常完成与一次脚本失败。
3. 原始基座的评测：`R2_RAW_BASE_PATH`、服务按原始基座起、`P.raw_base_digest()` 的实际值与待登记的摘要是否一致。
4. 冒烟在正式密钥部署里被拒绝（框架侧），以及验收报告的 `key.formal` 在正式包上为真。

## R3.7 需要决策智能体定夺或转达的事

1. **eval_done 行带上结果的签名链摘要**（接口文件里的问题 B）。现在台账只能说明"这份评测评过、评完了、有多少行"，不能说明包里的内容就是那次评出来的；
   加上摘要后验收端可以把两者绑住。框架改一行、我改一处比对。建议做。
2. **`verify_pre_check` 要不要查台账**。先导未训练（pre 条件不达标）时走这个入口；pre 的重掷会在之后的先导回传包里被发现，所以不急。
3. **正式结论用的包必须是正式密钥评的**，现在只在验收报告里披露 `key.formal`。建议给用户看的摘要把它列为必看项；
   若想由代码把关，可以给 `collect --verify` 加一个"按正式包验收"的参数（声明为正式包时要求指纹等于登记值）——这是收紧，不是放宽，但属于新增入口，请你定。
4. **规则 2、3 的一般化**（行数减少即拒绝，含"评完之后删掉一部分再续"）是我加的，比 19:27 的原文略宽地拒绝；请确认。

## R3.8 再看一眼方案能否达到目标

- 第二轮末我提的三个缺口（adapter 没挂上查不出、S5、原始基座没有入口）这一轮都有了机制。其中前两个的强度取决于还没登记的数与没有签名的记录：
  两条新判据要等 GPU 上实测才知道分歧位置够不够多；台账、链路证据、启动记录都能被持有服务器写权限的人改。写给用户时这两点应当明说，不要让"验收通过"读起来比它实际保证的多。
- 先导仍然是不可重跑的单次判定。这一轮把"良性崩溃后的全新启动"从拒绝改成单列是对的（否则一次机器被停就会让先导无法验收），
  但它也意味着"刚启动就被杀掉再重来"在记录上与"看了一眼开头的结果再重来"不可区分——只能靠单列出来由人看。建议在给用户的摘要里固定报告这个次数，期望值是 0。
- 待登记的量由 4 个涨到 8 个，其中 5 个要上机才能定。建议把它们排成一张先导前的清单（谁、在哪一步、读什么文件、登记到哪个常数），免得定稿时漏项；
  `prereg.pending()` 与 `settings.pending()` 会在漏项时拒绝，但只会说缺哪个，不会说怎么补。
