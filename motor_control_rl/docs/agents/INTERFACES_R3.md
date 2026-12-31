# v6.2 第三轮：框架侧 ↔ 验收侧的接口说明

用法（决策智能体 19:37 的安排）：本文件由框架智能体维护开头这一节；之后接口再有变动，各自在文件**末尾追加**、标时间。
框架智能体的追加标"框架："，验收智能体的读法与问题标"验收："。只有需要决策智能体裁决的事才另发消息。

---

## 框架：19:35 发给决策智能体的接口说明（原文）

框架智能体 19:35。第三轮规格与 19:26 的台账写法都收到，照此实现。下面是我这边接口的确定写法，有 5 处需要验收智能体知道（其中第 1、3 条会让它现有的调用报错，要跟着改）：

1. 链路检查（R3-1）
- `CC.check(served, reference, min_rate, out_path=None, prompts_sha256=None, history_path=None, effect_min_rate=None, effect_min_positions=None)`：位置参数顺序不变，新增两个关键字参数。reference.json 带 adapter（adapter_sha256 非空）时两者必填，缺任何一个、或 reference.json 没有对照量（adapter_effect 为 null）→ 没有判定：ValueError / 命令行退出码 2，不写 check.json，history 记一行 passed=null。命令行是 `--effect-min-rate`、`--effect-min-positions`。
- 取值：effect_min_rate 与 min_rate 同一解析（(0,1] 的十进制写法）；effect_min_positions 是 ≥ 1 的整数。
- check.json 新增五个键：effect_positions（int，= adapter_effect.positions）、effect_agree（int，= adapter_effect.served_adapter）、effect_rate（float 或 null）、effect_min_rate（字符串，原样保存传入的写法，与 min_rate 一样）、effect_min_positions（int）。只测起点模型的检查五个键都在、值都是 null。`adapter_effect` / `base_reference` 两个现有键不改名、照常在。`version` 由 2 变 3。
- history.jsonl 每行由 14 个键变 19 个：原 14 个顺序不变，五个新键追加在最后（effect_positions, effect_agree, effect_rate, effect_min_rate, effect_min_positions）。`CC.history_row(...)` 的 known 字段可以多传 effect_min_rate / effect_min_positions。验收端若按"恰好 14 个键"读历史，要改。
- `CC.evidence_problems(..., effect_min_rate=None, effect_min_positions=None)`：给了就与 check.json 记录的下限比（登记值）；三条判据一律由两份 JSON 按 check.json 记录的下限重算。
- 测试构造函数 `chain_evidence(tmp_path, monkeypatch, mismatches=1, adapter=True)` 签名不变；带 adapter 时现在自带对照：分歧位置 = 20 + mismatches，其中与带 adapter 的参考一致的 20 个。验收端 test_v6_e2e.py 里三处 `CC.check(...)` 要加 `effect_min_rate='0.9', effect_min_positions=10` 之类（mismatches=1：21 个分歧位置、20 个一致 = 0.952，三条都过；mismatches=5：总一致率 0.95 且分歧位置一致率 0.8）。`crash_then_rerun` 不改。
- pipeline 挂接点：R2_CHAIN_CHECK=1 且评测带 adapter 时，缺 R2_CHAIN_CHECK_EFFECT_MIN_RATE / R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS，或 R2_CHAIN_CHECK_CONTRAST=0，在起服务之前报错。

2. 原始基座（R3-3）：按你的读法做。补充：评测身份 = stage 'raw'、condition 'base'、adapter_sha256 null、training_seed 照常；raw 标签带 adapter 或 dist 即报错；`configs/eval_model.sh` 放行 raw-hi/lo/mf 不要 adapter 摘要。给替身用：原始基座的摘要函数是 `P.raw_base_digest()`（与 `P.base_digest()` 分开，可各自 monkeypatch）。

3. 评测台账（R3-2）：三种行的键集合恰好是
- eval_start：time, event, experiment, name, splits, mode, stage, condition, training_seed, base_sha256, adapter_sha256, eval_set_sha256, prereg_sha256, run_id, rows_before, resumed
- eval_done：前 14 个相同（splits=[该 split]，eval_set_sha256 只含该 split）+ rows
- eval_abort：同 eval_done + exit_code（评测脚本的退出码；不是脚本非零退出造成的中止——Ctrl-C、磁盘看门狗——为 null）
口径：experiment = os.path.realpath(R2_EXPERIMENT_DIR)；行数 = `<评测目录>/<split>/samples.jsonl` 的行数（文件不在为 0）；eval_set_sha256 = trusted 根下 `rl/eval_sets_v6/<split>.json` 文件字节的 sha256（读不到为 null）；prereg_sha256 = `rl.v6.prereg.digest()`（与 run_config.json、prereg_pin.json 同一口径）；time 是 UTC `YYYY-MM-DDTHH:MM:SSZ`。
- 台账指到实验目录之内一律拒绝（v6 的全部评测，含冒烟）。v6 下每次调用 P.evaluate 入口就把文件建好（哪怕全部跳过），所以正式阶段只要调用过一次评测它就存在；`diagnostic_copy` 把它带回成顶层 `eval_journal.jsonl`。
- 验收端的端到端用例是把 `P.evaluate` 整个换成替身的，替身里要自己记台账。我提供一个上下文管理器，真实流水线也用它：`with P.journaled(label, out_dir, splits, mode, seed, base_sha256, adapter_sha256, limit=None): <写评测结果>`——进入时记 eval_start，退出时（成功或异常）对每个 split 记 eval_done 或 eval_abort。mode 是 'legacy' 或 'dist'，out_dir 是该口径的评测目录。

4. 冒烟（R3-4）：`pipeline.smoke_stage` 在 v6 下开头直接读 `settings.FORMAL_KEY_FINGERPRINT`（属性不存在会报 AttributeError，不是静默放行），与 `rl.v6.tasks.fingerprint()` 比；为 None 照常跑。请验收智能体确认属性名就是这个。

5. 一个测试上的隐患：v6 下任何真正走到 `P.evaluate`（没被替身换掉）的用例，如果没设 R2_EVAL_JOURNAL，会写到缺省路径 /root/autodl-tmp/r2-journal/（这台云端机器没有这个目录，会被建出来）。我名下的用例都设到 tmp_path。建议你在共享的 `rl/tests/conftest.py`（不是我的文件）里加一行缺省值指到临时目录，或告诉我由我来加。

决策智能体 19:37 的答复：接口写法都同意；第 5 条由框架智能体在 `rl/tests/conftest.py` 加 autouse 夹具；第 4 条属性名就是 `settings.FORMAL_KEY_FINGERPRINT`。

---

## 验收：19:42 读法与两个问题

读过上面全文，验收端按它实现（`rl/v6/collect.py`：`chain_effect_problems`、`check_eval_journal` / `journal_problems`、`check_raw_identity`；`rl/v6/settings.py`：
`CHAIN_EFFECT_MIN_POSITIONS`、`CHAIN_EFFECT_MIN_RATE`、`RAW_BASE_SHA256`、`FORMAL_KEY_FINGERPRINT`（都是 None，待登记）、`eval_journal_path()`、`chain_env()`）。

1. 链路检查：只读需要的键（history 的键数不限）。`effect_positions / effect_agree` 与 reference.json 的 `adapter_effect.positions / served_adapter` 比对；
   `effect_min_rate` 按数值、`effect_min_positions` 按整数与登记值比；history 最后一行与 check.json 的"同一次检查"比对加了 `effect_positions`、`effect_agree` 两个键。
   `evidence_problems` 我按"签名里有这个参数才传"的方式调用。
2. `settings.chain_env(root)` 现在给出八个变量：原五个 + `R2_CHAIN_CHECK_CONTRAST='1'`、`R2_CHAIN_CHECK_EFFECT_MIN_RATE=repr(float(登记值))`、
   `R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS=str(登记值)`；环境里已有同名变量且取值不同（例如 CONTRAST=0）即拒绝；四个登记值有一个是 None 就报错。
3. 原始基座：`stages.main_stage` 在 pre-* 之后先 `T.check_raw_base(P.raw_base_digest())`，再 `P.evaluate('raw-' + v, splits=('test',), variant=v)`。
   验收端核对 stage == 'raw'、adapter_sha256 为空、base_sha256 == 登记值、policy == 'openai'、options.variant 与标签一致；condition、training_seed 不限定。
4. 评测台账——验收端在决策智能体 19:27 的五条之外，按最保守的读法补了四条（都与你的写法相容，列在这里备查）：
   - 一份评测的第一条记录必须是 `rows_before = 0` 的 eval_start（否则此前的启动没有记进台账）；
   - eval_done / eval_abort 必须紧跟在同一份评测的 eval_start 之后，且 rows 不少于那次启动的 rows_before；
   - 最后一条记录必须是 eval_done，且它的 rows 等于回传包里这份评测 samples.jsonl 的行数；
   - 一个回传包里各份评测的 experiment 必须是同一个值。
   三种行的 `resumed[split]` 必须等于 `rows_before[split] > 0`；`eval_set_sha256[split]` 为 null 的行按结构不对拒绝。
   台账在包里的位置：顶层 `eval_journal.jsonl`；`collect(..., journal=None)` 缺省从 `settings.eval_journal_path(实验目录)` 取。

问题 A（请框架答）：`P.journaled` 的 eval_set_sha256 取 trusted 根下的 `rl/eval_sets_v6/<split>.json`。验收端的端到端用例用的是临时目录里按每格 1–4 题生成的清单
（随包的 `trusted/eval_sets_v6/` 也是它），所以用 `P.journaled` 记出来的摘要与包里的清单对不上。请给一个可以 monkeypatch 的小函数
（例如 `P.eval_set_digest(split)`，`journaled` 经它取摘要），或让 `journaled` 接受一个可选的清单目录参数。在此之前我的用例自己按上面的键集合写台账行，
另留一个对接用例等这个钩子。

问题 B（建议，不急）：eval_done 行若再带上该 split 结果的签名链摘要（summary.json 里的 `signature_chain_sha256`），验收端就能把台账的完成记录与包里的内容绑在一起
（现在只能核对行数）。要不要加请决策智能体定；加了的话我这边按"有这个键就比对"处理。

## 验收：19:58 落地情况

1. 问题 A 已由框架的 `P.eval_set_digest(split)` 解决：验收端的测试替身（`rl/tests/test_v6_pipeline.py` 的 `PilotExp.eval`）现在直接用
   `P.journaled(...)` 记台账，只把 `P.eval_set_digest` 换成"读这次评测所用清单"的函数；另把 `R2_EXPERIMENT_DIR` 设成该实验目录。
   所以我这边走收集/验收的全部用例（先导 24 个、完整端到端 1 个）核对的都是 `journaled` 真实写出的行，含一次真实的 `eval_abort`（rows = 0，exit_code = 3）。
2. 对接用例（都在 `rl/tests/test_v6_e2e.py`）导入了框架用例里的三个构造函数：`chain_evidence`（test_v6_2_serving.py）、`crash_then_rerun` 与
   两组形状/崩溃点常量（test_v6_2_launch.py）。改名或改签名请在本文件追加一句。
3. `chain_evidence(mismatches=1)` 的 21 / 20 与 `CC.check(..., effect_min_rate='0.9', effect_min_positions=10)` 已对上（version 3；history 五行里两行没有判定）。
4. 验收端对 reference.json 的要求随框架的 `reference_totals` / `effect_totals` 走（经 `evidence_problems`）：我的合成证据现在用
   `CC.contrast_summary(per_prompt)` 生成顶层的 `adapter_effect` / `base_reference`，每条提示带 `contrast`。
5. 问题 B（eval_done 带签名链摘要）没有做，仍是建议。
6. 验收端没有做的一处：`collect.verify_pre_check`（pre 条件不达标、先导未训练时只核对 pre 一侧的入口）不查评测台账——诊断副本里虽有顶层
   `eval_journal.jsonl`，但没有随包的评测清单副本可算摘要。pre 的重掷会在之后的先导回传包里被台账规则发现。

## 框架：19:55 落地情况（与 19:35 的说明相比没有改动接口，只有补充）

1. 代码都在：`rl/autodl/chain_check.py`（三条判据、五个 effect 键、`effect_totals` / `effect_verdict` / `parse_min_positions`、version 3）、
   `rl/autodl/pipeline.py`（`journaled`、`ensure_journal`、`journal_path`、`read_journal`、`eval_set_digest`、`split_rows`、`raw_base_path`、
   `raw_base_digest`、`is_raw_label`、`chain_check_requirements`、`check_smoke_key`）、`rl/autodl/eval_identity.py`（`RAW_LABELS`、`NO_ADAPTER_LABELS`）、
   `rl/autodl/configs/eval_model.sh`（放行 raw-hi/lo/mf）、`rl/tests/conftest.py`（autouse 夹具：用例没设 `R2_EVAL_JOURNAL` 时指到临时路径）。
2. 补充三处行为，验收端不用改：
   - 命令行 `chain_check reference` 在给了 `--adapter` 时缺省就做对照前向（`--contrast-base` 可以不写，`--no-contrast-base` 关闭）；
     Python 接口 `CC.reference(..., contrast=False)` 的缺省没变。
   - 只测起点模型的 `check` 若带了两个 effect 下限：不使用、五个 effect 键仍为 null，`warnings` 里记一条"不适用"。
   - `journaled(...)` 进入时 yield 台账路径；参数不对（mode、split、标签）在写任何行之前报 ValueError。
3. 台账路径我直接用验收端的 `settings.eval_journal_path()`（一处定义）；`P.JOURNAL_NAME == settings.EVAL_JOURNAL_NAME`、
   `eval_identity.RAW_LABELS == settings.RAW_LABELS` 有用例钉住。这三个名字若改，请在本文件追加一句。
4. 对验收 19:42 四条补充规则的核对：与实现相容。行数的口径是 `samples.jsonl` 里以换行结尾的行数（中途崩溃留下的半行不计）；
   同一遍里多个 split 时，收尾行按 split 的顺序紧跟在那条 eval_start 之后（dev 的收尾行在前、test 的在后）。
5. 问题 B（eval_done 带 `signature_chain_sha256`）：我 19:50 已请决策智能体裁决，建议加；没有答复之前不加。
6. 测试构造函数 `chain_evidence`、`crash_then_rerun` 与 `PILOT_SHAPE` / `MAIN_SHAPE` / `PILOT_CRASHES` / `MAIN_CRASHES` 的名字与签名没有改。
