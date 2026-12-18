# v6.2 交付说明：模型框架智能体（运行时 LoRA 服务链）

2026-12-17 17:05（UTC+8）。工作树 `/tmp/bv62`；对照 `/tmp/bv61`（只读）。规格：`SPEC_V62.md` §0、§2、§5 与四条中途补充
（splits=() 只跑 dist / 任意 adapter 目录 / `dist_label`；dist 那一遍 `--timeout 600`；generation_config 裁决取 (b)；K 与温度只接受两种组合）。

## 0 结论先行

- 六项任务与四条补充都已实现并测试。全量测试 `673 passed, 20 skipped`（v6.1 基线 548 passed, 4 skipped；增量来自三个人的新测试，
  其中我的新文件 89 个用例通过、1 个因云端没有 torch 跳过；该用例在带 torch 的 `/home/claude/work/pv` 环境里通过）。
- 没有改任何现有测试；没有改 `rl/v6/` 下任何文件。
- 云端验证不到的东西都在 §7 列成了逐条的服务器核对步骤。**最要紧的三条**：vLLM 的 `--help=all` 里确有三个 LoRA 参数（§7-1，不需要 GPU）；
  `chain_check collect` 依赖的响应格式（§7-4）；参考前向与评测服务同时占用 GPU 时的显存与耗时（§7-5）。正式阶段现在强制做链路保真检查
  （`stages.chain_ready`：下限与提示摘要未登记时不启动；登记后每个带 adapter 的评测之前都做）。登记所需的实测正是 §7-4/5，
  而先导里第一次用到它是在 50 步训练之后的 pilot-post 评测，所以 §7-6（经 pipeline 的挂接点整链走一遍）也应在先导之前做。
- 中途发现并已上报的一件事：分布口径（temperature 1.0）经 OpenAI 服务端时会套用模型 `generation_config.json` 的 top_k=20、top_p=0.8，
  与训练 rollout 不同。决策智能体已在服务器核实并裁决（请求侧显式化，评测智能体实现）。完整记录见 §8.1。

## 1 改了哪些文件、每处的理由

| 文件 | 行数变化（对 v6.1） | 说明 |
|---|---|---|
| `rl/autodl/pipeline.py` | +226 −2 | `evaluate` 拆成 v5/v6 两条路径、`dist`、链路检查挂接点 |
| `rl/autodl/serve.py` | +68 −7 | v6 的三个 LoRA 参数、无值开关的展开、`main()` |
| `rl/autodl/eval_identity.py` | +16 −5 | `pre-hi/pre-lo/pre-mf` 身份（v6.1 缺陷） |
| `rl/autodl/configs/eval_model.sh` | +44 −1 | 放行 pre-* 标签；K/温度透传与校验；dist 的 `--timeout 600`；模型名与 adapter 的一致性 |
| `rl/autodl/chain_check.py` | 新建，539 行 | collect / reference / check |
| `rl/tests/test_v6_2_serving.py` | 新建，1414 行，52 个测试函数（参数化后 90 个用例） | 见 §5 |
| `/home/claude/work/agents/framework/sft_merge_v2.py` | 新建，157 行（10.8 KB，xz 后 4.5 KB） | 见 §9 |
| `/home/claude/work/agents/framework/test_sft_merge_v2.py` | 新建，271 行 | 见 §9 |

sha256 前 16 位（写本文件时）：pipeline.py `01985b33e0d0ea12`、serve.py `88e770b0c949c4f5`、eval_identity.py `aef490e7ce109b8b`、
eval_model.sh `d2c32595a50a11d5`、chain_check.py `a91b0e6e78bf056e`、test_v6_2_serving.py `f49fbae4ff091573`、
sft_merge_v2.py `16f5cb57e2c0614b`、test_sft_merge_v2.py `976e132573bf0f5e`。

### 1.1 `rl/autodl/pipeline.py`

- **`evaluate(label, adapter=None, splits=SPLITS, limit=None, out_label=None, seed=None, extra=(), variant=None, dist=None)`** 只做分派：
  `R2_TASKSET=v6` → `evaluate_runtime_lora`；否则 → `evaluate_merged`（给了 `dist` 则报错）。
- **`evaluate_merged`**：v6.1 的 `evaluate` 函数体**逐字未改**（只换了函数名和文档串第一行）。这是"v5 逐行不变"的落实方式：
  与 v6.1 的差别用 `diff` 一眼可见，并有测试把函数体的源码摘要钉住（`test_v5_evaluate_body_is_the_v61_body_verbatim`）。
- **`evaluate_runtime_lora`**（v6）：
  - 不调用 `merge_adapter`，不建 `r2-eval-*` 临时目录；磁盘检查一律 `eval_base`。
  - 服务进程的环境：`R2_EVAL_MODEL_PATH=MODEL_PATH`；带 adapter 时 `R2_ADAPTER_PATH=<adapter 绝对路径>`、`R2_LORA_NAME=r2-lora`，
    不带时两者显式置空（不继承外层环境的残留）；`OPENAI_MODEL` 不动（服务名不变）。
  - 评测子进程与 extra 命令的环境：带 adapter 时在上面的基础上把 `OPENAI_MODEL` 换成 `r2-lora`；不带时与服务进程相同。
  - 顺序：起服务 → `wait_ready`（未改）→ 链路检查挂接点 → 旧口径 `eval_model.sh` → extra → 分布口径 `eval_model.sh` → 停服务。
  - 旧口径那一遍显式给 `R2_EVAL_K=1`、`R2_EVAL_TEMPERATURE=0`；分布口径那一遍 `R2_EVAL_OUT=<名字>-t1`、`R2_EVAL_K=8`、
    `R2_EVAL_TEMPERATURE=1.0`、`R2_EVAL_SPLITS=<dist 尚未完成的 split>`，`R2_EVAL_STAGE` 与旧口径相同。
  - 幂等：旧口径目录与 dist 目录各自按 `eval_complete` 判断；都完成且 extra 的输出都在 → 不起服务。返回值是旧口径目录。
  - `splits=()` 加 `dist`：只跑 dist 那一遍，服务照常启动，完成判定只看 dist 目录（补充 1）。
  - `adapter` 可以是任意 PEFT adapter 目录；评测身份的 adapter 摘要是 `artifact_digest(adapter)`（补充 2）。
- **`dist_label(name)`** = `name + '-t1'`（纯拼接，与 `rl/v6/settings.dist_label` 对任何名字返回相同的值；补充 3）。
- **`dist_plan(dist, splits)`**：校验 `dist`，在起服务之前报错。
- **`chain_check_settings()` / `chain_check()` / `ChainCheckFailed`**：链路保真检查的挂接点，见 §4 与 §1.5。
- **`check_runtime_adapter(adapter)`**：起服务前的快速检查（有 `adapter_config.json`；秩不超过 `defaults.json` 的 `lora_rank`）。
- 常数 `LORA_NAME='r2-lora'`、`DIST_SUFFIX='-t1'`、`DIST_K=(8,)`、`DIST_TEMPERATURES=(1.0,)`（测试核对它们与 `rl/v6/settings.py` 一致）。
- 模块文档串与 `smoke_stage` 里的注释补了 v6.2 的说明（冒烟的"合并后 serve"在 v6 下是"运行时挂 LoRA 的 serve"，文件名仍叫 `merged.jsonl`）。

### 1.2 `rl/autodl/serve.py`

- `arguments(env)` 仍返回字典（现有测试按键取值）。v5 的字典与 v6.1 逐项相同；v6 追加
  `'--enable-lora': None`、`'--max-lora-rank': '64'`（取 `defaults.json` 的 `lora_rank`），`R2_ADAPTER_PATH` 非空时再加
  `'--lora-modules': '<R2_LORA_NAME>=<R2_ADAPTER_PATH>'`。
- **值为 `None` 的键是无值开关**。新函数 `command_line(args)` 把字典展开成命令行：`None` 只输出键，字符串输出"键 值"，
  其他类型报错。v6.1 的 `[x for kv in args.items() for x in kv]` 放不进无值开关（会把 `None` 交给 `execv`）。
- `check_cli(help_text, args)`：对**每个**要传的键做存在性检查，三个新参数自动覆盖；报错文案与 v6.1 相同（`vLLM CLI 缺少 <键>`）。
  仍然是子串匹配（见 §8.7）。
- 入口挪进 `main()`（`__main__` 只调用它），行为不变，便于用替身测试。
- 文档串记录了 generation_config 的事实与裁决；**没有**加 `--generation-config` / `--override-generation-config`，也没有留开关。

### 1.3 `rl/autodl/eval_identity.py`

- 新常数 `PRE_LABELS = ('pre', 'pre-hi', 'pre-lo', 'pre-mf')`。四个标签的身份相同：阶段 `pre`、条件 `base`、无 adapter；带 adapter 摘要仍拒绝
  （`pre 不得有 adapter`）。其余标签的行为逐项未变。
- 复现 v6.1 的缺陷：`expected_identity('pre-hi', …)` → 条件被算成 `'pre-hi'`，落到"非法评测阶段"。正式先导第一步
  `P.evaluate('pre-hi', …)` 以 openai 策略写评测清单时必崩；v6.1 的测试没发现，是因为测试里的 pre-hi 用的是 `mock_bad` 策略，不走评测身份。
- `rl/v6/collect.pilot_binding` 对 pre-hi 的两个条件（`stage == 'pre'`、`adapter_sha256 is None`）有端到端测试覆盖（§5），
  其中一条调用真实的 `pilot_binding`（v6.2 版，读四份 dev 评测）。

### 1.4 `rl/autodl/configs/eval_model.sh`

- 第 10–13 行：`pre|pre-hi|pre-lo|pre-mf` 不要求 `R2_ADAPTER_SHA256`，其余标签照旧要求（v6.1 的另一半缺陷）。这四个标签与
  `eval_identity.PRE_LABELS` 的一致性有测试。
- v6 分支新增（v5 分支一行未动）：
  1. `R2_EVAL_K`（缺省 1）只接受 `1`、`8`；`R2_EVAL_TEMPERATURE`（缺省 0）只接受 `0`/`0.0`（归一成 `0`）与 `1`/`1.0`（归一成 `1.0`）。
     用 `case` 按字符串逐个比对，不做数值运算；带空格、`08`、`8.0`、`1.00`、`1e0`、`01` 等一律退出码 2。
  2. 只接受两种组合：K=1 配温度 0、K=8 配温度 1.0；交叉组合退出码 2（决策智能体 16:55 的追加指令；我在收到之前已按同样的理由做了）。
  3. 透传 `--samples-per-task <K> --temperature <温度>`；K>1 时另加 `--timeout 600`，K=1 不加（补充 2）。
  4. 评测身份与请求模型名的一致性：`R2_ADAPTER_SHA256` 非空 → 必须有 `R2_LORA_NAME` 且 `OPENAI_MODEL` 等于它；
     为空 → `OPENAI_MODEL` 不得等于 `R2_LORA_NAME`。理由见 §3-4。
  5. `R2_EVAL_SPLITS` 设置了但为空 → 退出码 2（未设置仍是缺省三个 split）。理由见 §3-5。

### 1.5 `rl/autodl/chain_check.py`（新）

三个子命令，重依赖只在 `torch_scorer` 一个函数里 import（有测试按语法树核对）。

- `collect --prompts P.jsonl --out served.jsonl [--workers 1] [--top-logprobs 1]`：请求体 = 评测旧口径的请求（model、messages、
  temperature=0、max_tokens、n=1）加 `logprobs=true、top_logprobs=1、return_tokens_as_token_ids=true`；`max_tokens` 取环境
  `MAX_RESPONSE_LENGTH`（缺省 `defaults.json` 的 1024，与 `eval_model.sh` 同源）。每条提示存一行：`id、model、max_tokens、token_ids、
  logprobs、alt_ids、alt_logprobs、finish_reason、prompt_tokens、completion_tokens`。**不存回答文本、地址、凭据**。
  贪心与 top_k / top_p 无关（每个位置取 logit 最大的 token），所以请求里不带这两个参数，文档串里写明了（裁决第三条）。
- `reference --base B [--adapter A] --prompts P.jsonl --served served.jsonl --out reference.json [--device auto]`：fp32 载入基座，
  有 adapter 时用 peft 挂上（不合并）；对"`apply_chat_template(add_generation_prompt=True)` 的提示 token + 服务端输出 token"做一次前向，
  位置 `len(提示)-1+i` 的 logits 预测服务端输出的第 i 个 token。输出含规格要求的 `{positions, agree, rate, per_prompt}`，另有只报告的诊断量。
- `check --served … --reference … --min-rate X [--prompts-sha256 H] [--out check.json]`：先核对 reference 确实是对这份 served 做的
  （served 文件摘要、提示 id 与顺序、每条的位置数、合计与 rate 自洽），再判定。**`--min-rate` 是必填参数，代码里没有默认值**。
  退出码：0 通过；3 不达标（消息含"基础设施问题，不计入先导判据"）；2 输入不自洽或参数不合法。
- 纯函数（都有测试）：`parse_prompts`、`parse_served`、`request_body`、`token_id`、`parse_response`、`sampled_not_top1`、
  `compare_positions`、`margin_histogram`、`summarize`、`parse_min_rate`、`decide`、`check_consistency`、`choose_device`、`weight_bytes`、
  `reference_rows`（参考模型以可注入的 `scorer` 给出）。

## 2 现有测试的修改

**没有。** 我逐个查过可能编码"v6 评测要合并"的地方：

- `test_v6_pipeline.py::test_launch_serve_adapter_hooks`：只断言 `--max-model-len`，照过。
- `test_phase1_fix.py` 的 `smoke_flow` 夹具：把 `pipeline.evaluate` 整个换成替身（签名里没有 `variant`/`dist`），`smoke_stage` 调用它的方式未变，照过。
  其中注释写"合并 adapter 后 serve"，断言的只是文件名 `merged.jsonl`，我保留了文件名。
- `test_phase1_verl.py::test_serve_vllm_arguments`、`test_no_sglang_leftovers_in_runtime_code`、`test_shell_defaults_runtime_inside_root`、
  打包与内容扫描（`test_v6_bundle.py` 会把新文件一起扫）：照过。

`test_v6_pipeline.py`、`test_v6_gate_prereg.py`、`test_v6_freeze.py`、`test_v6_e2e.py` 相对 v6.1 的差异不是我改的。

## 3 我自行决定的细节（逐条）

1. **v5/v6 拆成两个函数而不是在一个函数里加分支**。代价是起服务那十来行重复了一遍；好处是 v5 路径可以逐字核对。
2. **挂载的触发条件是 `R2_ADAPTER_PATH` 非空**，此时必须有合法的 `R2_LORA_NAME`（字母数字开头，只含字母数字与 `_ . -`）。只有名字、没有目录 → 不挂载。
3. **三处拒绝重名**：`OPENAI_MODEL` 等于 `r2-lora` 时 `evaluate`（v6）直接拒绝；`serve.lora_arguments` 拒绝模块名等于服务名；
   adapter 目录路径含 `=` 或 `,` 时拒绝（vLLM 的 `名=目录` 写法按"恰好一个等号、不含逗号"解析——这一条是我对 vLLM 源码的记忆，未在服务器验证，
   但拒绝这类路径无论如何是安全的）。
4. **`eval_model.sh` 里评测身份与请求模型名的一致性检查**（规格之外）。理由：v6.1 起的服务本身就是合并后的模型，请求哪个名字都一样；
   v6.2 里按服务名请求得到的是基座。手工评测时如果忘了把 `OPENAI_MODEL` 设成 `r2-lora`，评测清单会登记 adapter 摘要而实际评的是基座，
   没有任何报错。这条检查把它变成退出码 2。pipeline 给的环境自然满足。
5. **`R2_EVAL_SPLITS` 设置了但为空时报错（只在 v6 分支）**。原写法 `${R2_EVAL_SPLITS:-dev test ood}` 在空串时退回"三个 split 都评"，
   其中包括只该用一次的 test。v6.2 引入了 `splits=()`，这个隐患离触发更近了一步；pipeline 侧也保证不会带着空列表调用脚本。v5 分支保持原样。
6. **`dist` 只接受 `{'k': 8, 'temperature': 1.0[, 'splits': …]}`**：k 不是 8、温度不是 1.0、未知键、`splits` 写成字符串、非法或重复的 split、
   最终没有任何 split，都在起服务之前 `ValueError`。`splits` 缺省与旧口径的 `splits` 相同。
7. **评测子进程的顺序是 旧口径 → extra → dist**（规格只说 dist 在旧口径之后）。extra 只有冒烟在用，冒烟不带 dist。
8. **旧口径那一遍显式给 `R2_EVAL_K=1`、`R2_EVAL_TEMPERATURE=0`**，不带 adapter 时显式清空 `R2_LORA_NAME`、`R2_ADAPTER_PATH`：外层环境里的残留不得改变评测。
9. **adapter 路径转成绝对路径**再交给服务与检查子进程（它们的工作目录是 trusted 根，不是调用者的当前目录）。
10. **`expected_identity` 接受 pre-* 标签时不区分 v5/v6**（函数本身不看任务集）。v5 的导入端 `required` 里没有这些标签，行为不受影响。
11. **链路检查的判定只看总的逐位置一致率**（预注册的口径），其余量只报告：服务端提示 token 数与本地渲染是否相同、不一致位置上的参考 logit 差及分档、
    各提示一致率的最小值、空输出条数、服务端输出的 token 是否是它自己的首选。阈值比较用精确有理数（`49/50` 对 `0.98` 算通过，不受浮点舍入影响）。
12. **`R2_CHAIN_CHECK` 只认空、`0`、`1`**，写成 `yes`/`true` 报错而不是当成"关"。开关与输入的错误在起服务之前报出。
13. **`R2_CHAIN_CHECK_SCOPE`**（缺省 `adapter`）：只在带 adapter 的评测之前做，与预注册条文"每个带 adapter 的评测之前"一致；`all` 时起点模型的评测之前也做（只测基座）。
    `settings.chain_env` 已固定为 `adapter`。
14. **链路检查每次起服务做一次**，产物覆盖写到 `<R2_CHAIN_CHECK_DIR>/<评测目录名>/`；不做"上次通过就跳过"。
15. **参考前向的设备 `auto`**：选空闲显存最多且放得下的 GPU（占用按"盘上权重 × 2 + 8 GB"估），放不下退到 CPU 并打印一行说明。
16. **`collect` 缺省逐条发请求**（`--workers 1`），结果不受批内组合影响。
17. **`--top-logprobs`**（缺省 1，规格的取值）。原因见 §8.6：vLLM 返回的候选列表把实际输出的 token 排在第一个，取 1 时拿不到别的候选，
    "服务端输出的 token 是不是它自己的首选"这一项此时是 `None`（无从判断），不是 0。
18. **`pipeline.dist_label` 是纯拼接**。我最初加了"名字已以 -t1 结尾则报错"的保护，为了与 `settings.dist_label` 对任何输入都相同，去掉了。
19. **`sft_merge_v2.py`** 的自行决定见 §9。

## 4 新增的环境变量

| 变量 | 谁设置 → 谁读 | 含义 |
|---|---|---|
| `R2_LORA_NAME` | pipeline → `serve.py`、`eval_model.sh` | 运行时 LoRA 的模块名，固定 `r2-lora`；不带 adapter 时为空 |
| `R2_ADAPTER_PATH` | pipeline → `serve.py`（已有变量，v6 下含义变了） | v5：交给 `merge_adapter`；v6：非空即运行时挂载 |
| `R2_EVAL_K` | pipeline → `eval_model.sh` | 每题回答数，`1`（缺省）或 `8` |
| `R2_EVAL_TEMPERATURE` | pipeline → `eval_model.sh` | 温度，`0`（缺省）或 `1.0` |
| `R2_CHAIN_CHECK` | 操作者 / `settings.chain_env` → pipeline | `1` 启用链路保真检查；空或 `0` 不做（默认） |
| `R2_CHAIN_CHECK_PROMPTS` | 同上 | 固定提示文件（jsonl，每行 `{"id":…, "messages":[…]}`）；启用时必需 |
| `R2_CHAIN_CHECK_MIN_RATE` | 同上 | 逐位置一致率下限；启用时必需，**没有默认值** |
| `R2_CHAIN_CHECK_DIR` | 同上 | 输出根目录；启用时必需。产物在 `<目录>/<评测目录名>/{served.jsonl, reference.json, check.json}` |
| `R2_CHAIN_CHECK_DEVICE` | 可选 | 参考前向的设备：`auto`（缺省）、`cuda:N`、`cpu` |
| `R2_CHAIN_CHECK_SCOPE` | 可选 | `adapter`（缺省）或 `all` |
| `R2_CHAIN_CHECK_PROMPTS_SHA256` | 可选 | 登记的提示文件摘要；给出时 `check` 核对 |

日志：`<实验>/logs/<名字>-serve.log`、`-eval.log`、`-extra.log`（原有），新增 `<名字>-t1-eval.log`（dist）与 `<名字>-chain.log`（链路检查）。

手工评测（不经 pipeline）在 v6.2 下的写法：起服务前 `export R2_ADAPTER_PATH=<adapter> R2_LORA_NAME=r2-lora R2_EVAL_MODEL_PATH=$MODEL_PATH`；
评测时 `OPENAI_MODEL=r2-lora bash rl/autodl/configs/eval_model.sh`（dist 再加 `R2_EVAL_K=8 R2_EVAL_TEMPERATURE=1.0 R2_EVAL_OUT=<原目录>-t1`）。

## 5 新测试覆盖了什么（`rl/tests/test_v6_2_serving.py`）

替身：`pipeline.run`、`wait_ready`、`stop_group`、`Popen`、`disk.check`、`ensure_exclusive`、`base_digest` 换成记录调用的替身；
`eval_model.sh` 用一个记录参数的假 `python` 真实执行；HTTP 层把 `urlopen` 换成替身。不起服务、不联网。

- v6 有 adapter：不调用 merge；服务参数含三个 LoRA 参数；评测子进程与 extra 的 `OPENAI_MODEL` 是 `r2-lora`，服务名不变；磁盘检查 `eval_base`；幂等。
- v6 无 adapter：带 `--enable-lora --max-lora-rank`，没有 `--lora-modules`；请求服务名；外层环境的残留变量被清掉。
- v5（未设置与 `v5` 各一次）：仍先合并，服务的是合并目录，没有任何 LoRA 参数；函数体摘要钉住；`dist` 报错。
- dist：第二遍写到 `<out>-t1`、同一次服务、环境变量逐项核对；两个目录各自幂等（分别删掉一边的 summary 再跑）；`splits=()` 只跑 dist；
  `out_label` 与中间检查点目录；未完成时报出 `<名字>-t1/<split>`；15 种非法 `dist` 都在起服务前被拒。
- pre-hi：三个标签的身份、带 adapter 仍拒、其余标签不变；`from_environment`；以 openai 策略真实跑一遍 `rl.v6.eval.run`，清单里的身份满足
  `pilot_binding` 对 pre-hi 的两个条件；`eval_model.sh` 放行；脚本与 `PRE_LABELS` 一致。
  另有一条（17:03 加）按 pipeline 的做法生成四份 dev 评测（pre-hi、pilot-post 及各自的 `-t1` 目录；dist 用评测智能体的 `_eval(samples=8)`），
  交给真实的 `rl/v6/collect.pilot_binding`：接受，且 `-t1` 目录的评测身份与旧口径逐项相同。`_eval` 若不再支持 `samples` 参数，这条会跳过并写明原因。
- `eval_model.sh`：缺省调用（K=1、温度 0、**没有 `--timeout`**）；dist 调用（`--samples-per-task 8 --temperature 1.0 --timeout 600`）；
  20 种非法 K/温度；6 种交叉组合；空的与非法的 split；模型名与 adapter 的一致性；v5 分支不读这些变量；
  pipeline 给出的四种环境原样交给真实脚本都能通过。
- serve：无值开关的展开；LoRA 参数校验；`main()` 的 `--help=all` 检查对三个新参数各缺一个时分别报错，检查不过不启动。
- 冒烟：真实的 `smoke_stage` + 真实的 `evaluate`（v6）走运行时 LoRA，同步正对照的采集命令请求 `r2-lora`。
- 链路检查挂接点：默认不调用；启用后位于 `ready` 与 `eval` 之间，三条命令的参数逐项核对；退出码 3 → `ChainCheckFailed`，服务已停、不评测；
  其他退出码原样抛出；10 种配置错误在起服务前报出；`SCOPE`。
- `chain_check` 纯函数、`collect`（含命令行入口）、HTTP 重试规则、`reference` + `check` 的端到端（参考模型用替身）、输入不自洽的七种情形。
- **`reference` 的真实前向**（需要 torch/transformers/peft，云端系统 Python 跳过，`pv` 环境通过）：随机初始化的 2 层 Qwen3 小模型 + 非零 LoRA；
  同一模型逐 token 贪心生成的序列，参考前向逐位置完全一致（带 adapter 与只有基座各一次）；"服务端"用基座而参考带 adapter → 一致率 < 0.9、check 退出码 3；
  只改最后一个输出 token → 恰好最后一个位置不一致；只改第一个 → 第 0 个位置不一致。后两条是专门防"位置差一位"的。
- pipeline 的常数与 `rl/v6/settings.py` 一致；新文件在训练包清单里且通过静态内容扫描。

## 6 测试命令与输出

```
cd /tmp/bv62 && . /tmp/env62.sh && python3 -m pytest rl/tests -q -p no:cacheprovider          # 2026-12-17 17:04
.........sssssssssssssss................................................ [ 93%]
.............................................                            [100%]
673 passed, 20 skipped in 54.20s

python3 -m pytest rl/tests/test_v6_2_serving.py -q -p no:cacheprovider -rs
........................................................................ [ 80%]
................s.                                                       [100%]
SKIPPED [1] rl/tests/test_v6_2_serving.py:1354: could not import 'torch': No module named 'torch'
89 passed, 1 skipped in 1.15s

/home/claude/work/pv/bin/python -m pytest rl/tests/test_v6_2_serving.py -q -p no:cacheprovider     # torch 2.8.0 CPU、transformers 4.57.1、peft 0.17.1
..................                                                       [100%]
90 passed in 12.90s

PYTHONDONTWRITEBYTECODE=1 python3 -m pytest /home/claude/work/agents/framework/test_sft_merge_v2.py -q -p no:cacheprovider
8 passed, 3 skipped in 0.09s
PYTHONDONTWRITEBYTECODE=1 /home/claude/work/pv/bin/python -m pytest /home/claude/work/agents/framework/test_sft_merge_v2.py -q -p no:cacheprovider
11 passed in 14.04s
```

20 个跳过：4 个是 v6.1 基线就有的（torch / verl）；1 个是我的（`reference` 的真实前向，需要 torch）；15 个在 `test_v6_freeze.py`
（"预注册为草稿：冻结清单只能在定稿后生成"，不是我的文件）。

过程中见过的失败：16:25 前后全量有 2 个失败，`test_v6_e2e.py::test_collect_and_verify_pilot` 与
`::test_v82_v83_autodl_side_rejects_forged_pilot_materials`，报错是找不到 `pre-hi-t1/dev/manifest.json`，调用栈在 `rl/v6/collect.py` 与
`rl/v6/stages.py`（决策智能体当时正在把先导改成四个评测目录）。与我的文件无关，稍后的全量里已经没有了。
我自己的端到端用例原先调用了 `collect.pilot_binding`，同一时刻因同一原因失败；按决策智能体的提醒先改成只断言我名下的部分（清单里的身份字段），
评测智能体的分布口径合进来之后（17:03）又补了一条把两份 `-t1` 评测也生成出来、走真实 `pilot_binding` 的用例。
评测智能体的交付说明记了 16:45 那一遍全量里我的 `test_eval_model_sh_passes_k_and_temperature` 失败过一次：那是我正在改脚本与测试
（两个文件相隔 6 秒落盘）时被别人的全量跑到了，不是遗留问题。

另外手工做过、不在测试里的两件事：
- 用 `/tmp/sftsmoke` 的小模型夹具走了一遍 `chain_check reference` 与 `check` 的命令行：带 adapter 的参考对"带 adapter 生成的输出" 80/80，
  `check` 退出码 0；只用基座的参考对同一份输出 1/80，`check` 退出码 3，消息含"基础设施问题，不计入先导判据"。
- 用评测智能体当时的 `rl/v6/eval.py` 核对了脚本透传的两组参数都被它的命令行接受（用不存在的评测集，只看参数解析）。

## 7 云端测不到、必须在服务器上验证的清单

云端没有 vLLM、没有 GPU、没有真实模型。下面每条写了怎么验证；任何一步都不要把 `OPENAI_API_KEY` 回显出来。

1. **（不需要 GPU）vLLM CLI 确有三个参数**。`serve.check_cli` 是按 `--help=all` 的文本检查的，文本里没有就拒绝启动。
   ```bash
   python -m vllm.entrypoints.openai.api_server --help=all > /tmp/vllm_help.txt 2>&1
   for f in --enable-lora --max-lora-rank --lora-modules; do grep -c -- "$f" /tmp/vllm_help.txt; done     # 三个数都应 ≥ 1
   ```
2. **经 `rl.autodl.serve` 起带 adapter 的服务**（此前手工验证的是直接敲 vLLM 命令行，没有经过 serve.py）。
   ```bash
   export R2_TASKSET=v6 R2_EVAL_MODEL_PATH=$MODEL_PATH R2_ADAPTER_PATH=<某个 final_adapter> R2_LORA_NAME=r2-lora
   python -m rl.autodl.serve > /tmp/serve.log 2>&1 &
   curl -s -H "Authorization: Bearer $OPENAI_API_KEY" $OPENAI_BASE_URL/models | python -c "import json,sys;print([m['id'] for m in json.load(sys.stdin)['data']])"
   ```
   应同时列出服务名与 `r2-lora`。再去掉 `R2_ADAPTER_PATH`、`R2_LORA_NAME` 起一次：只有服务名，且能正常应答（`--enable-lora` 而不挂模块）。
3. **冒烟整链**：新实验目录里 `R2_TASKSET=v6 python -m rl.autodl.pipeline smoke`。期望：`smoke_report.json` 通过；`logs/` 里没有 `*-merge.log`；
   `logs/smoke-eval-serve.log` 里 vLLM 打印的参数含 `lora_modules`；`lora_sync` 通过（现在比较的是 verl 验证输出与"运行时挂 LoRA 的服务"）。
4. **`chain_check collect` 的响应格式**（三个我无法在云端确认的假设都在这里现形）。服务按第 2 步起好后：
   ```bash
   OPENAI_MODEL=r2-lora python -m rl.autodl.chain_check collect --prompts <P.jsonl> --out /tmp/cc/served.jsonl --top-logprobs 2
   python - <<'EOF'
   import json
   for r in map(json.loads, open('/tmp/cc/served.jsonl')):
       print(r['id'], len(r['token_ids']), r['completion_tokens'], r['prompt_tokens'], r['finish_reason'], r['token_ids'][-1:],
             sum(a is not None for a in r['alt_ids']))
   EOF
   ```
   看：(a) 没有报"token 不是 token_id:<整数> 形式"——即 0.11.0 支持请求级的 `return_tokens_as_token_ids`；(b) `len(token_ids)` 等于
   `completion_tokens`；(c) `finish_reason` 为 stop 时最后一个 token 是不是结束符（151645）——是或不是都能用，只是要知道；
   (d) 最后一列等于 token 数——即取 2 个候选时每个位置都拿到了"另一个候选"。
5. **`reference` 在真实模型上的显存、耗时与数值**，同时标定阈值。服务仍开着（占 0 号卡）：
   ```bash
   python -m rl.autodl.chain_check reference --base $MODEL_PATH --adapter <同一个 adapter> --prompts <P.jsonl> \
          --served /tmp/cc/served.jsonl --out /tmp/cc/reference.json            # --device auto：应落到空闲的那块卡
   python -c "import json;d=json.load(open('/tmp/cc/reference.json'));print({k:d[k] for k in ('positions','agree','rate','min_prompt_rate','max_margin_at_disagreement','margin_histogram','prompt_token_mismatches','served_sampled_not_top1','device')})"
   ```
   期望：`prompt_token_mismatches` 为 0（服务端渲染的提示与 `apply_chat_template` 的 token 数相同——`sync_check.py` 文档串里那条
   "未在 GPU 上逐 token 核对"的假设）；`served_sampled_not_top1` 为 0；`rate` 接近 1，不一致位置的 logit 差集中在小的那几档。
   再做三个对照以确定下限并确认检出力：按服务名请求 + 不给 `--adapter`（只测基座，bf16 对 fp32 的底噪）；换一个 adapter 重复；
   拿"LoRA 服务的输出"配"不给 `--adapter` 的参考"（应明显低于下限）。下限与 `sha256sum P.jsonl` 登记进 `settings.CHAIN_MIN_RATE / CHAIN_PROMPTS_SHA256`。
   单卡机器上 `auto` 会退到 CPU（每条提示一次几千 token 的 fp32 前向，估计分钟级，**未实测**）。
6. **挂接点整链**：设好四个 `R2_CHAIN_CHECK*` 变量后经 pipeline 跑一次带 adapter 的评测（可以就是冒烟）。看 `<目录>/<名字>/check.json`、
   `logs/<名字>-chain.log`、三步总耗时，以及检查期间 `nvidia-smi` 上参考模型在哪块卡。
7. **dist 那一遍在真实并发下**：`logs/<名字>-t1-eval.log` 里有没有超时重试；K=8、每个 1024 token、`R2_EVAL_WORKERS` 个并发请求时单次请求的耗时离 600 秒多远。
8. **中间检查点目录能被 vLLM 加载**：`<运行目录>/adapters/step_50` 里除 adapter 文件外还有 `sha256.json`（`final_adapter` 也有，已验证过；step_N 没验证过）。
9. **`sft_merge_v2.py --check-only` 对现有的 v3 合并目录**（命令见 §9）。期望答案位置上的一致率明显高于 v1 的 40/41；合并目录的摘要前后不变。
10. **服务日志里有没有 API key**（见 §8.3）：`grep -c -F -- "$OPENAI_API_KEY" <实验>/logs/*-serve.log`，只看计数。
11. **未验证也未测试的组合**：`R2_SERVE_TP` 或 `R2_SERVE_DP` 大于 1 时的 LoRA 服务。

固定提示文件的生成（示例，**未运行**；调用与服务器上跑过的 `r2-hostcheck/render_prompts.py` 相同，只是输出换成 messages）：
```python
import json
from rl.v6 import tasks, prompt as P
tasks.configure()
train, _ = tasks.training_refs(400, 2)
picked, seen = [], set()
for ref in train:                                    # 每个族、难度 1/3/5 各取一道；具体取哪些预留题由决策智能体定
    key = (ref['family'], ref['difficulty'])
    if key not in seen and ref['difficulty'] in (1, 3, 5):
        seen.add(key); picked.append(ref)
with open('chain_prompts.jsonl', 'w') as f:
    for ref in picked:
        public = tasks.reconstruct(ref, splits=tasks.TRAIN_SPLITS)['public']
        f.write(json.dumps(dict(id=tasks.uid(ref), messages=P.render_prompt(public, 'C-hi')), ensure_ascii=False) + '\n')
```

## 8 顺带发现的其它缺陷

### 8.1 分布口径的采样缺省（已核实、已裁决）

- **现象**：vLLM 的 OpenAI 服务端在缺省的 `--generation-config auto` 下，把模型目录 `generation_config.json` 里的采样参数当作
  "请求未给出时的缺省值"（vLLM 文档《OpenAI-Compatible Server》：服务端默认套用模型仓库的 `generation_config.json`；要关掉须传
  `--generation-config vllm`）。`serve.py` 有意不传 `--generation-config`（为了停止符与训练一致），所以是 auto。
  `rl/harness/client.py` 的请求体只有 model、messages、temperature、max_tokens、n。训练 rollout 由 verl 直接构造 `SamplingParams`
  （verl 0.6.1 的 `rollout.yaml`：temperature 1.0、top_k −1、top_p 1），不经过这一层。
- **核实**（决策智能体在服务器上做的）：合并目录的 `generation_config.json` 是 temperature 0.7、top_k 20、top_p 0.8，没有 repetition_penalty；
  vLLM 启动日志有 `Using default chat sampling params from model: {'temperature': 0.7, 'top_k': 20, 'top_p': 0.8}`；
  训练的 hydra 配置是 temperature 1.0、top_k −1、top_p 1、n 8。
  我在云端能拿到的旁证只有 Ollama 上该模型的参数块（temperature 0.7、top_k 20、top_p 0.8）与 verl 源码，所以当时标的是"未验证"。
- **后果**：不显式给 top_p / top_k 的 temperature 1.0 请求，实际是"温度 1 + top_k=20 + top_p=0.8"的截断采样。预注册草稿里
  "其余采样参数取服务端缺省（top_p = 1、不限 top_k）"不成立。此前所有经同一客户端做的温度 1 探测（`sft_probe.py`，含 v3 验收与 E5b/E6 的温度 1 读数）
  都是在截断采样下测的。temperature 0 不受影响：贪心与 top_k / top_p 无关，且 generation_config 里没有惩罚项。
- **裁决**：取 (b)——dist 模式的请求由评测端显式带 `top_p=1.0、top_k=−1`（`rl/harness/client.py` 加可选参数，`rl/v6/eval.py` 传入）。
  `serve.py` 不加任何 generation-config 参数、不留开关；`chain_check collect` 是贪心请求，按现状。
- **以后怎样再核对**（不需要 GPU）：
  ```bash
  cat $MODEL_PATH/generation_config.json
  grep -a -i "sampling param" <实验>/logs/*-serve.log
  ```
- **留意**：R17 门槛所依据的 E6 读数是截断采样下的；先导改用纯采样后两者的测量条件不同。任何别的工具在温度 > 0 下打这台服务而不显式给
  top_p / top_k，得到的仍是截断采样。

### 8.2 `eval_model.sh` 的 split 缺省写法

`${R2_EVAL_SPLITS:-dev test ood}` 在变量"设置了但为空"时也退回三个 split。v6 分支我改成报错（§3-5）；**v5 分支按约束没动**，隐患还在。

### 8.3 评测服务的 API key 走命令行（未验证）

`serve.py` 用 `--api-key <值>` 把本机评测服务的 key 放在 vLLM 的命令行里：`ps` 能看到；我记得 vLLM 启动时会把非缺省参数打进日志，
若包括 api_key，它就进了 `<实验>/logs/*-serve.log`，而 `diagnostic_copy` 会把 64 MB 以下的日志带回——与 F10"回传不带 serve.key"的意图相违。
核对见 §7-10。若属实，可改为经环境变量 `VLLM_API_KEY` 传（vLLM 支持），不出现在命令行与日志里。v5 也用这段代码，我没有动。

### 8.4 `expected_identity('post-base-<种子>', …)` 被接受

得到阶段 `post`、条件 `base`（要求 adapter 摘要）。v6.1 就如此，没有调用方会产生这个标签，只是条件白名单里的 `base` 本不该出现在 post 标签里。

### 8.5 仍按"合并后起服务"写的文档与文案（不在我可改的范围内）

- `rl/autodl/disk.py`：预算表的"合并评测临时模型 r2-eval-* 8.1 GB"、`peak_estimates` 的 eval 一项、`STAGE_DATA_GB['eval_merged']` 对 v6 已不适用
  （README 的磁盘预算表由它生成）。之前 FRAMEWORK.md 提过的"预算没算 SFT 合并目录约 8 GB"也仍然成立。
- `rl/autodl/README_AUTODL.md`（第 66、200、258–264 行附近）与 `AUTODL_CHECKLIST.md`（第 244、256、275 行附近）：冒烟与手工评测的步骤、
  预期日志、`closer_to_merged` 的解释。v6.2 的手工评测写法见 §4 末尾。
- `rl/autodl/smoke.py` 的 `sync_agreement` 报错文案与 `sync_check.py` 的文档串里的"合并 adapter"。

### 8.6 vLLM 的 `top_logprobs` 把实际输出的 token 排在第一个（未验证）

这是我对 vLLM 源码的记忆：每个位置的候选字典先放实际输出的 token，再放按概率排序的前 k 个，接口再取前 `top_logprobs` 个。于是 `top_logprobs=1`
只拿得到实际输出的 token 自己，看不出它是不是首选。规格写的是 `top_logprobs=1`，我照做了，并加了 `--top-logprobs`：取 2 时才有检出力。
§7-4 的 (d) 会确认这一点。它不影响判定（判定只用一致率）。

### 8.7 `serve.check_cli` 是子串匹配

`'--model' in help_text` 对任何含 `--model-…` 的帮助文本都成立，对这个键等于没查。v6.1 就如此；为了 v5 行为不变我没有改成按词边界匹配。
三个新参数的名字没有这种前缀重叠。

### 8.8 dist 评测不可逐位复现

温度 1 的请求没有带 `seed`，服务端的采样随请求到达顺序与批内组合而变；中断后续跑的 dist 目录由两段随机流拼成。统计上无碍，但同一 adapter 重评不会得到相同的行。

### 8.9 链路检查的产物含输出 token id

`served.jsonl` 存的是服务端在固定提示上的输出 token id，可以解码回回答文本；对 RL 检查点应按回答文本同等对待（盲法）。`settings.chain_env` 把输出目录
定在 `<实验>/chain-check`，在实验目录之内，`diagnostic_copy` 会把它带回。`check.json` 与 `reference.json` 不含文本或 token id 序列以外的内容
（`reference.json` 含不一致位置的下标与 logit 差）。正式 collect 目前不收这些文件。

## 9 `sft_merge_v2.py`

位置 `/home/claude/work/agents/framework/sft_merge_v2.py`；原 `sft_merge.py` 未动。

- **自检的改法**：v1 用一条 41 个 token 的人造提示，全部位置（含提示位置）都比，v3 合并时 40/41 = 0.9756 < 0.98 被判失败。
  v2 从 `--check-data`（SFT 数据格式）里等间隔取 `--check-n`（缺省 8）条真实"提示 + 参考答案"，序列与 `sft_train.py` 相同
  （生成提示 + 答案 + `<|im_end|>`），只在答案位置（含结尾的 `<|im_end|>`）上比较"合并前（基座 + adapter，PEFT，合并精度）"与
  "合并后（从盘上重新载入，存盘精度）"的首选 token。
- **阈值参数化**：`--tol-top1`，缺省 0.98 保留。通过 = 一致率 ≥ 阈值（精确有理数比较）且最大 logit 差 < adapter 效应最大值（v1 的第二个条件保留）。
- **写进 MERGE_INFO 的 `check`**：`positions、agree、top1_agreement、tol_top1、max_abs_logit_diff_merged_vs_peft、adapter_effect_max_abs、ok、
  data、data_sha256、device`，以及 `per_prompt`：每条的 `row、prompt_tokens、positions、agree、max_abs_logit_diff、adapter_effect_max_abs、
  disagreements`（每个不一致位置的下标与合并前首选、次选的 logit 差，最多 20 个）。
- **我自行决定的**：
  1. `--check-only --merged <目录> --report <结果.json>`：不合并、不往合并目录里写任何东西，只对已有目录做自检。π_SFT v3 的合并目录摘要已登记，
     目录不能再动，所以需要这个模式。测试核对了目录摘要前后不变。
  2. 合并始终在 CPU 上做，与 v1 的算术相同；`--device`（缺省 auto）只决定自检前向在哪里跑。真实提示有几千个 token，CPU 上每次前向估计要几分钟（未实测），
     每条提示三次前向。云端核对过：同一份基座与 adapter，v1 与 v2 合出的 `model.safetensors` 逐位相同。
  3. `digest` 改成分块读（v1 把每个分片整个读进内存），结果与 `eval_identity.artifact_digest` 相同（有测试）。
  4. 内存：每条自检提示暂存答案位置的全词表 logits，约"答案 token 数 × 词表 × 4 字节"（450 × 15 万 ≈ 0.27 GB）。
- **文件大小**：10.8 KB，超过简报建议的 8 KB（中文注释占了不少）；xz 压缩后 4.5 KB。需要我压到 8 KB 以内的话可以删文档串。
- **测试**：纯函数 8 个（系统 Python）；端到端 3 个需要 torch（`pv` 环境通过）：合并产物与非权重文件逐字节相同、只自检不动目录、拿错 adapter 核对时退出码 3
  并列出不一致位置、bf16 存盘时"首选被翻转的位置，其合并前首选与次选的 logit 差不超过两倍的 logit 误差"。
- **对 v3 合并目录补做自检**（服务器，建议用空闲的 GPU；路径按实际填）：
  ```bash
  python sft_merge_v2.py --base <Qwen3-4B-Instruct-2507 原始基座> --adapter <r2-sft3/v3 的 SFT adapter> \
         --merged <r2-sft3/v3/merged> --check-only --report <r2-sft3/v3/merge_check_v2.json> \
         --check-data <v3 的 SFT 数据 jsonl> --check-n 8 --device cuda:1
  ```
  注意：随机小模型上 bf16 存盘的一致率只有 97% 左右（logit 近乎并列），这不代表真实模型；真实模型上的数字要以这一步为准。

## 10 需要别人配合或定夺的事

1. **冻结与清单**（决策智能体）：我改了 4 个已冻结的文件、新增 1 个进包的文件（`rl/autodl/chain_check.py`，打包白名单按目录自动收入）和 1 个测试文件；
   `BUNDLE_FILES_v6.json` 与 `FREEZE_R2M1_v6.json` 需要重新生成。
2. **文档与 `disk.py`**（§8.5）：谁来改。
3. **§8.3 的 API key**：核实后是否改成环境变量传递（会动到 v5 也用的代码）。
4. **§8.9**：`served.jsonl` 是否要排除在诊断回传之外；正式 collect 是否收 `check.json`。
5. **`eval_model.sh` 里两条规格之外的检查**（§3-4 模型名与 adapter 一致、§3-5 空 split 报错）：如果不要，告诉我删掉。
6. **是否对 v3 合并目录补做 §9 的自检**，把结果写进预注册的 `merge_selfcheck_disclosure`。

## 11 追加：K 与温度的组合（决策智能体 16:55 的指令）

脚本只接受（K=1，温度 `0` 或 `0.0`）与（K=8，温度 `1` 或 `1.0`）；K=1 配 1.0、K=8 配 0（含只设其中一个、另一个取缺省而形成的交叉）都以退出码 2
报"非法组合"。这一条我在收到指令之前已经实现（当时的理由：K=1 配温度 1.0 会按旧口径的行格式写出温度 1 的单答结果，下游会把它当成温度 0 的评测来读），
指令到达后核对过取值写法与指令一致，未再改动。测试：`test_eval_model_sh_rejects_cross_combinations`（6 种）、
`test_eval_model_sh_passes_k_and_temperature`（两种合法组合与等价写法）。pipeline 侧 `dist` 只接受 k=8 且温度 1.0，旧口径那一遍固定给 1 与 0。
