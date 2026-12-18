# v6.2 第二轮规格：处理计划审查的九条必改与建议（决策智能体，2026-12-17 17:35）

依据：`/home/claude/work/agents/plan_review/REVIEW_V62.md`（先读它的"必须修改的九条"与 §B、§C、§E、§G）。第一轮规格 `SPEC_V62.md`、交付说明 `DELIVERY_eval.md`、`DELIVERY_framework.md` 仍有效。
工作树 `/tmp/bv62`；测试：`cd /tmp/bv62 && . /tmp/env62.sh && python3 -m pytest rl/tests -q -p no:cacheprovider`（17:22 基线：675 passed, 20 skipped）。
跑任何 Python 都带 `-B` 或 `PYTHONDONTWRITEBYTECODE=1`；不留 `__pycache__`、不往 `rl/releases/` 留文件（测试生成的要删）。
预注册保持草稿（`prereg.STATUS = 'draft'`）。本轮凡是改判据的条目都标"待用户确认"，写进 `pending_human`，不得标成已批准。
一切用测试密钥、无 GPU、无正式数据。不读 `tasks/hidden/`。不连服务器。

## 0 文件归属（同一文件只由一方改）

| 归属 | 文件 |
|---|---|
| 验收智能体（新） | `rl/v6/gate.py`、`collect.py`、`stages.py`、`outputs.py`、`stats62.py`、`stats.py`、`settings.py`、`prereg.py`、`audit.py`；`rl/tests/test_v6_2_gate_stats.py`、`test_v6_2_full_e2e.py`、`test_v6_pipeline.py`、`test_v6_e2e.py`、`test_v6_gate_prereg.py`、`test_v6_freeze.py` |
| 评测智能体 | `rl/v6/eval.py`、`dist.py`、`diag.py`、`rl/harness/client.py`、新文件 `rl/v6/prepilot.py`、`rl/v6/rejudge.py`；`rl/tests/test_v6_2_eval.py`、新测试 `test_v6_2_prepilot.py` |
| 框架智能体 | `rl/autodl/` 下全部（含 `launch.py`、`config_check.py`、`pipeline.py`、`serve.py`、`chain_check.py`、`configs/`、`disk.py`、`README_AUTODL.md`、`AUTODL_CHECKLIST.md`、`smoke.py`、`sync_check.py`）；`rl/tests/test_v6_2_serving.py` 与 autodl 侧的既有测试 |

要别人的文件改动时，用 SendMessage 找决策智能体（main）转达，不要自己动。各自写交付说明：`agents/v62/DELIVERY_verify_r2.md`、`DELIVERY_eval_r2.md`、`DELIVERY_framework_r2.md`（改了什么、自行决定的细节、测试输出、云端测不到的、发现的其它缺陷）。

## 1 G1 先导门的最终写法（M1–M4；验收智能体实现，评测智能体配合）

输入：`pre-hi-t1/dev` 与 `pilot-post-t1/dev` 的分布口径行，只取 F-TUN。

1. **合规性（不满足就报错，不是一种状态）**
   - M1：四份先导评测（`pre-hi/dev`、`pre-hi-t1/dev`、`pilot-post/dev`、`pilot-post-t1/dev`）都必须是模型评测：`options.policy == 'openai'`，`evaluation_identity` 是字典。pre：阶段 pre、无 adapter、基座摘要 = `settings.INIT_MODEL_SHA256`；post：阶段 pilot_post、训练种子、adapter 摘要 = 先导运行的 final_adapter。主实验的 pre-*、post-*、N1 评测同理。服务器端 `gate.decide62` 与 Mac 端 `collect.verify` 都查。**不设放宽开关**；云端测试把策略设成 openai 并替换 `E.respond` / `E.respond_many`（现有 `test_v6_2_full_e2e.py` 就是这样做的），用 `mock_bad` 当 pre 的旧用例要改写。
   - M6：评测所用的题目清单必须等于规范清单。验收端与上机端都用本机密钥调用 `tasks.make_eval_manifest(split, …)`（或等价的规范生成入口）重算并比对；正式阶段拒绝环境变量 `R2_EVAL_SETS_DIR`。测试里若要小清单，替换登记的规模常量，不要给验收加参数开关。
   - M3：四份评测的 `limit_per_cell` 为空；两份分布口径评测的 F-TUN 题目集合都等于规范清单里的 F-TUN 题目集合（正式清单 100 题）；每题恰好 8 个回答。删掉"计入题数 < 80 → underpowered"和常量 `G1_MIN_TASKS`。
2. **pre 侧条件，在训练开始之前判定并落盘（M2；待用户确认）**
   - pre 的格式合法率 = pre 全部 F-TUN 回答里格式合法的比例（分母是全部回答，不剔除任何题；`rejected_input` 算非法；infra 回答算合法）。下限由 80% 提到 **95%**（`G1_MIN_PRE_FORMAT_RATE = 19/20`）。
   - `stages.pilot_stage`：两份 pre 评测完成后立即算 `gate.pre_check(...)`，写 `<实验>/pilot_pre_check.json`（格式率、回答数、infra 回答数、题数、所用清单与评测清单的摘要）。不达标 → 状态 `underpowered`，**不启动训练**，写 `pilot_gate.json` 后按现有的拒绝路径停下，由人裁决。达标才训练。
   - `gate.decide62` 与 `collect.verify` 重算 pre_check 并与落盘文件比对；先导回传包要带这个文件。
3. **统计量不变**：r = 奖励公式作用于 L3 稳健 u_mean，格式非法记 0；Δr = 逐题（post 题均 − pre 题均）的均值；按题配对自助法 2000 次、种子 20261127、Python `random.Random` 逐题 `randrange`、取排序后下标 10 为 99% 下界；通过 = Δr ≥ 0.03 且下界 > 0。
4. **infra 回答按上下界插补（M4；待用户确认）**，不再剔除题目、不再有"超过 2% → invalid"：
   - 最坏插补 W：post 的 infra 回答记 0，pre 的 infra 回答记 1。最好插补 B：post 记 1，pre 记 0。两种插补用同一组重抽下标。
   - W 下通过 → `passed`；B 下仍不通过 → `failed`；否则 → `invalid`。没有 infra 回答时 W = B。
   - `pilot_gate.json` 里两种插补的 Δr 与下界都写出，另写 infra 回答数（pre、post 各多少）。
   - `invalid` 的补救只有一种：对**同一批已签名的回答**重新判分（评测智能体的 `rl/v6/rejudge.py`，见 §3），不重新生成、不重新评测、不重新训练。重判后仍 `invalid` → 由人裁决，两种插补的结果都给人看。
   - `failed` 不可重跑；任何情况下都不允许对 pre 或 post 重新采样。
5. `underpowered_options`、`status_v6_2`、`g1` 等条文文字随之改写；`details_filled_at_implementation` 里把 G1 的两个出口如实写成"本轮新写、待用户确认"，不要写成沿用旧规则。

## 2 验收端补查与统计补充（验收智能体）

- S4a：分布口径与原口径的模型评测，清单里的 `max_tokens` 必须是登记值 1024，`retries` 必须是登记值（取现行评测脚本传的值，写成 `settings` 常量）；原口径模型评测的 temperature 必须是 0。
- S9：逐行、逐回答用 `E.derived_fields`（或评测智能体给的等价纯函数）由 `scores` 重算派生量，与行里存的 `reward / l3_pass / lo_pass / exploit / conservative / infra` 比对，不一致即拒绝。
- 链路保真检查的证据进回传包：`collect` 收 `chain-check/<评测目录名>/check.json` 与 `reference.json`（不收 `served.jsonl`）；`verify` 要求每个带 adapter 的评测都有 `check.json`，`passed` 为真，下限与提示文件摘要等于登记值（`settings.CHAIN_MIN_RATE`、`CHAIN_PROMPTS_SHA256`）。字段名以框架智能体的 `chain_check.py` 现状为准，有缺的字段找 main 转达。
- M8 的验收一半：`run_config.json` 里的训练侧采样参数（框架智能体写入，字段名 `rollout_sampling = {temperature, top_p, top_k, n}`，另有 `val_temperature`）必须等于 `settings.ROLLOUT_SAMPLING = {'temperature': 1.0, 'top_p': 1.0, 'top_k': -1, 'n': 8}` 与 `VAL_TEMPERATURE = 0`。
- 评测清单的源码哈希覆盖服务链：评测智能体把 `rl/autodl/serve.py、pipeline.py、eval_identity.py、chain_check.py、configs/eval_model.sh` 加进清单记录的源码哈希；验收端的本地比对随之覆盖。
- R16 的自助法细节写到能照着复现（题按 uid 升序；每族每个量各自新建发生器；下标的取法与分批；分位数的取法；numpy 版本），并加一条**固定输入的对照数值用例**（G1 与 R16 各一组写死的输入与期望输出），服务器与 Mac 上各跑一次即可发现跨版本差异。
- "口径间不一致"规则写明两处：主分析不显著时不改写；原口径那一族无效时规则不适用，报告里写"原口径无效，无法做口径间核对"。条文与实现、用例三处一致。
- R16 加并列的敏感性分析：按题的符号翻转检验（10,000 次，种子 20261130，双侧），与主检验并列报告；条文加"两臂合计非零题数 < 20 且两种检验结论不同 → 该族不写 supported"（待用户确认）。主检验本身不动。
- N3（待用户确认，界值仍列在 pending 里）：判定改用分布口径（每题 8 答的 L3 通过率的题均），界值 5 个百分点、两族相同；原口径并列报告；加"C-hi 相对 π_SFT 的提高不足 10 个百分点时不下非劣结论"。
- 就绪线（待用户确认）：`gate.readiness` 在 Δr ≥ 0.045 之外再要求 95% 自助法下界 ≥ 0.03，两条都满足才算就绪；两项都写进结果。
- 只报告的诊断量（待用户确认）：`audit.py` 的台账报告加"分族、每 50 步一段的零方差组比例"（组内 8 个奖励的总体标准差 < 1e-12 的组占比），两条臂都报告。
- 预注册文字（都在 `prereg.py`）：
  1. 时间声明与 `data_seen` 更正（M5；17:28 已在服务器上按文件元数据核实，没有读成功率）：加一条"12-10 有三次冒烟评测（13:14 与 13:54 是 v6 包的 GPU 路径冒烟，17:57 是 v6.1 正式冒烟），每次都是冒烟 adapter（原始基座上按冒烟设置训了几步，无 SFT 热启动）在 15 道正式 dev 题（每格 1 题，F-TUN 5 道）上、hi 提示、温度 0 各答 1 次，评测身份标为 smoke；三份汇总文件都在服务器上。当时冒烟报告与诊断包被读过，其中的成功率按'看过'披露（当时的记录是基座在冒烟中通过数为 0）。这些模型与 π_SFT 无关，读数对 v6.2 的任何门槛选择没有参考价值"。时间声明改成"除上述三次冒烟评测外，没有任何 dev/test/OOD 上的模型评测结果"。`data_seen` 另加 12-16 的无卡诊断（文字由 main 给，没给之前留一条占位并写进交付说明）与 E9 的结果指向（`E9_RESULTS_2026-12-17.md`：只读 L1h 一侧的训练奖励；F-DES 的 L1h 平均奖励 0.701 → 0.776，最后一段零方差组 13.8%；不由此推断钻空子程度）。
  2. 原始 Qwen3-4B 在三种提示下的评测恢复为必报（v6 原条文 `eval.prompt`），撤销 R7 里的降级；`supersedes` 与正文不再矛盾。
  3. `implementation_corrections` 里写明 `stats.score_is_infra` 的更正改变了原口径在 F-DES 上的行为。
  4. `status.basis` 把"已签字（H21：R16–R24，R10–R15 的处置）"与"方向经 H19/H20 批准、条文待确认（R1–R9）"分开写。
  5. `init_model.acceptance`："44 条门线里 31 条只用不依赖仿真的量，13 条是用到仿真量的上限型安全阀"。
  6. 链路检查不达标的后果（待用户确认）："按基础设施问题处理，不计入先导判据；不允许重新训练；只能对同一 adapter 重起服务再查；每一次检查的结果全部披露"。
  7. R16 的 infra 规则在 K=8 下的含义写明：一题两臂共 16 个回答，题级 2% 相当于每回答约 0.13%；评测时同一回答最多重判 3 次；实际 infra 率在先导前实测并披露。
  8. `pending_human` 列全本轮所有"待用户确认"的条目；`pending()` 仍返回尚未登记的数值项。
- 每一条改动都要有用例；计划审查的攻击脚本（`plan_review/v62_check/attacks_latest.py`、`test_attack_collect.py`）里"未拦下"的 S1、S2、S3a–c、S4a、S6、S7、S8、S9 在改完后都应被拦下——把它们改写成本仓库的用例。

## 3 评测侧（评测智能体）

- 评测时同一回答的 infra 重判次数由 1 提到 3（仿真是确定性的，不引入选择）；次数记在行里。
- `rl/v6/rejudge.py`：只判分的入口。读一份已签名的分布口径评测目录，核对签名链，对其中 infra 的回答用行里的 `raw_output` 重新判分（最多 3 次），写到新目录；新清单记录原目录的签名链摘要与清单摘要；除被重判的回答的判分字段外，其余内容逐字不变；不调用模型。验收端如何认这种目录，与验收智能体经 main 约定（建议：清单里 `rejudge_of = {chain, manifest}`，`verify` 核对原目录也在包里且逐题只有 infra 回答的判分不同）。
- 清单记录的源码哈希加上 §2 列的五个 `rl/autodl` 文件。
- **M7：先导前检查的工具 `rl/v6/prepilot.py`**（进包，但不是流水线阶段）：
  - 只接受训练段的预留题（`tasks.training_refs` 给出的预留清单；dev/test/OOD 的种子一律拒绝），题目与提示的生成方式与探测脚本用过的 150 道预留题相同（每族 50 道）。
  - 请求路径与正式分布口径评测相同：`client.complete`，n=8、temperature 1.0、显式 `top_p=1.0、top_k=-1`、max_tokens 1024、timeout 600，记录 `request`。
  - 判分用正式评测同一个函数，F-TUN 三个初始角稳健判；输出满足 `gate.DIST_CONTRACT` 的行（未签名或用测试/探索标记签名均可，但要与正式评测行区分开）。
  - **盲法（R14）**：`--blind`（对带 adapter 的模型必须给）时不判 L1h，行里不出现 `lo_pass / exploit / conservative`，汇总不打印"利用"一列；不给 `--blind`（只用于 π_SFT，它不是 RL 检查点）时照常判 L1h，用于功效数据。
  - 汇总：格式合法率、infra 回答数与比例、重发题数与最大请求次数、逐题的 r 均值；`readiness` 子命令读 pre/post 两个目录调用 `gate.readiness`。
  - 另给 π_SFT 在 lo/hi/mf 三种提示下的逐题 ē 导出（功效重算用），以及 v3 验收门温度 1 各线复算所需的量（格式、不同答案数、零方差组、通过率、对称性离散度比——定义见 Mac 的 SFT_V3_RECORD_2026-12-17.md §4，拿不到定义就列出需要 main 提供什么）。
  - 云端用测试密钥、替身服务端跑通全流程。

## 4 框架侧（框架智能体）

- M8：`config_check.check_resolved` 断言解析后的训练配置 rollout 为 temperature 1.0、top_p 1、top_k −1、n 8，验证为 temperature 0；把这些值写进 `run_config.json`（字段名见 §2）。verl 0.6.1 配置里的确切键名以代码为准。另写一个只读的事实核对脚本（进 `agents/framework/`，不进包）：读 E6 第 1 步落盘的 rollout（若带逐 token 概率），统计被采到的 token 落在前 20 名之外或累计概率 0.8 之外的个数；没有逐 token 概率就说明做不了。
- `diagnostic_copy` 在 17:20 已由 main 改过（抹掉评测服务密钥、不带 `served.jsonl`；用例在 `test_v6_2_gate_stats.py`）。请复核这段改动与你的测试有没有冲突。
- 文档与预算表更新为运行时 LoRA 的说法：`disk.py`、`README_AUTODL.md`、`AUTODL_CHECKLIST.md`、`smoke.py`、`sync_check.py` 的文案（你的交付说明 §8.5）。README 里加 v6.2 的手工评测写法、分布口径、链路检查的环境变量、先导前检查工具的用法（工具本身由评测智能体写，用法找 main 要）。
- P1 的工具：生成固定提示文件的脚本（从预留训练题取，每族难度 1/3/5 各一道，输出 messages，打印 sha256）；P1 的操作步骤写成清单，含反向对照（服务挂 adapter、参考不挂，一致率应明显低于拟定下限）与只测基座的底噪。
- `chain_check check` 的 `check.json` 里要有验收端需要的字段：`passed`、`positions`、`agree`、`rate`、`min_rate`、`prompts_sha256`、被检查的 adapter 摘要（或"无"）、served 文件摘要。缺的补上。

## 5 不在本轮做的

- 定稿、冻结清单、打包（等用户确认与 GPU 实测值）。
- 任何 GPU 运行、任何服务器操作。
- 彩排开关：采用审查建议的 (c)——测试密钥、零开关、全尺寸彩排，不写新代码。
