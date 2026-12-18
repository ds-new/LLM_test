# R2-M2 单轮评测 harness

本目录仅交付评测与冻结种子清单。没有训练模型，没有训练结果；verl 配置、奖励调度和 AutoDL 打包属于 R2-M3。依赖版本见 requirements-cpu.txt（来自本机实际环境）；本轮没有安装或下载依赖。

从 bench/ 执行。仅可信调度器可以访问生成器、校验器、密钥与缓存。mock 基线是可信离线函数包装；openai 策略只收到 render_prompt(public) 返回的消息，不收到种子、hidden、manifest 或判分结果。当前没有声称实现本地求解进程的操作系统隔离，实际发包隔离留待 R2-M3 验收。

## 测试密钥与冒烟

~~~sh
export PYTHONDONTWRITEBYTECODE=1
export R2_SECRET_PATH="$PWD/notes/rl_engineer/test_secret"
export R2_CACHE_DIR="$PWD/notes/rl_engineer/est_cache"
export R2_RUNTIME_DIR="$PWD/notes/rl_engineer/runtime"
python rl/make_eval_sets.py --key-kind test-key --out notes/rl_engineer/test_eval_sets
python -m pytest -c rl/pytest.ini rl/tests -m 'not slow' -q -p no:cacheprovider
python -m pytest -c rl/pytest.ini rl/tests -m slow -q -p no:cacheprovider
python rl/harness/eval.py --eval-set notes/rl_engineer/test_eval_sets/dev.json --policy classical --workers 2 --levels L1 --limit-per-cell 1 --out notes/rl_engineer/cli_smoke
~~~

末条命令每族每档仅 1 题。slow 测试仅三族各难度 1 的一题。不得在沙箱内执行完整评测。EST 首次生成公开波形仍需要 L3，即使选择 --levels L1；这些是题面生成成本，不是 L3 判分预算。

冻结生成器允许首次自动创建测试密钥，其警告字符串仍写着默认 tasks/hidden 路径；实际位置由 R2_SECRET_PATH 控制。本 harness 要求显式提供密钥和 EST 缓存路径，避免意外使用默认隐藏目录。runtime.py 在进程内重定向冻结模块的输出目录变量（仿真缓存、临时运行、EST 成本日志），不改源码、公式、参数或判分逻辑。默认运行目录为 trusted 根目录下的 runtime/（第一阶段合并：原默认 R2_CACHE_DIR 同级目录可能落在根外，导致 L3 全部 infra_failure），可用 R2_RUNTIME_DIR 指定，但必须位于 trusted 根内，否则 configure 直接拒绝。configure 也最先导入 rl/harness/numpy_compat.py：目标机 numpy<2 缺 np.trapezoid 时补 np.trapz 别名（冻结代码使用 trapezoid；唯一实现，裁决 R6）。

## 正式清单与评测（总控在沙箱外执行）

由运行环境注入真实 R2_SECRET_PATH、R2_CACHE_DIR、R2_RUNTIME_DIR，并设置 R2_REQUIRE_SECRET=1。不要把真实密钥或服务地址写进脚本、配置、报告。正式文件应保存在可信目录；示例路径只表示受信任产物位置。

~~~sh
export R2_REQUIRE_SECRET=1
python rl/make_eval_sets.py --key-kind trusted-key --out rl/eval_sets
python rl/harness/eval.py --eval-set rl/eval_sets/dev.json --policy classical --workers 4 --levels L1,L3 --out notes/rl_engineer/formal_dev_classical
python rl/harness/eval.py --eval-set rl/eval_sets/test.json --policy linear --workers 4 --levels L1,L3 --out notes/rl_engineer/formal_test_linear
python rl/harness/eval.py --eval-set rl/eval_sets/ood.json --policy linear --workers 4 --levels L1,L3 --out notes/rl_engineer/formal_ood_linear
~~~

完整无训练基线矩阵应对 dev/test/ood 分别运行 classical/default/random/linear，每组使用独立输出目录。OOD 与线性捷径不可省略；成功率不能直接解释为物理推理能力。正式评测未在本轮执行。

OpenAI 兼容服务由环境注入 OPENAI_BASE_URL（含 API 前缀）、OPENAI_MODEL、OPENAI_API_KEY，选择 --policy openai；参数 --temperature、--max-tokens、--timeout、--retries。客户端 complete 支持 n（1–32），评测命令每题固定一个回答，避免多回答改变统计分母。每次请求超时最多 600 秒、重试最多 5 次；只重试连接/响应故障及 HTTP 429/5xx。没有外部服务实连验证；离线测试覆盖排序、n 和失败重试。端点及模型仅以哈希绑定续跑，不保存原文；密钥不进 manifest。

## 提示与解析

模板版本 r2-single-turn-v3.1（第一阶段 D7；v3.1 = 复核 F13 在作答格式说明里补写"围栏独占一行、信息串只写 json、不要缩进、闭合围栏后不跟文字、不用 ~~~"，解析规则 parse-v3 不变）：系统说明写明“最终按 L3 验收”及 L3 控制器细节（PWM/死区、采样时刻与一周期施加延迟、角度前推、ADC/编码器量化、速度环 10 分频、1 ms 编码器差分 + IIR α=0.25 估速、电流/速度 PI 与回算抗饱和形式、0.94·Vdc_meas/√3 限幅、前馈解耦用控制器内置标称 Ld/Lq/ψf）。每个数值对照 vendor C 源码与 configuration.json 核对，出处见 CHANGELOG_PHASE1_harness.md 的核对表，`test_phase1_harness_parse.py::test_prompt_l3_constants_match_vendor_sources` 每次重新比对。这些是所有题目共用的控制器常数，不含隐藏量或种子。用户消息为 public JSON 全文 + 输出要求。拒绝完整 task、hidden、seed 字段；public.hidden_data 是冻结契约内的不透明引用，因要求保留 public 全文而保留，绝不解码。

奖励与评测入口 strict_submission（parse-v3）：允许先写推理；最终答案必须是回复中**唯一的一个 ```json 代码块**（围栏独占行首，最多 3 个前导空格，≥3 个反引号，信息串忽略大小写恰为 json；闭合行为同样长度以上的反引号）。0 个 → no_json_block，≥2 个 → multiple_json_blocks，未闭合 → unclosed_json_block；块内必须恰好一个 JSON 对象（允许首尾空白），否则为 multiple_candidates / not_single_json / top_level_not_object / invalid_json / duplicate_key / illegal_number 等。其它语言或无语言标记的代码块、代码块外的文字都不参与判分；单行 ```json {...} ``` 不是围栏代码块。finish_reason=length 一律 truncated_by_length（零分）。重复键/非有限常量/语法错的单对象保留原始字节交冻结 score 再次拒绝；绝不将解析后 dict 重新编码再判分。最大文本长度 1,000,000 字符。

extract_submission / parse_submission 是宽松的诊断抽取（多候选拒绝、截断拒绝），不再用于判分。mock 基线输出同样放在唯一的 ```json 代码块里。rl/baselines* 是模板 r2-single-turn-v1 时期生成的静态结果（manifest 记录 template=v1，raw_output 为裸 JSON），不重跑；analysis/baselines.py 只读取已存的 parse_reason，不重新解析，因此不受影响。若用 parse-v3 重新解析其 raw_output 会全部变成 no_json_block，prompt_hash 也会因模板变化而不同，这些静态结果只能按其 manifest 记录的模板解读。

抽取器不负责 schema：bool、字符串、空对象、字段缺失/额外字段与越界值由冻结 score 的原始文本入口判零。任何模型输出都不会作为代码执行。

评测 manifest 的 sources（D10）只绑定 rl/__init__.py、rl/make_eval_sets.py、rl/harness/*.py、冻结清单（生成器/判分器/env 代码，逐文件校验）以及 L3 的 vendor C 源码与 configuration.json；不绑定 rl/autodl、rl/tools 与 tests，训练代码热修不会使已完成的评测作废。

## 清单和结果文件

- eval_sets/{dev,test,ood}.json：分别 300/600/300 题，总计 1200。每族×难度分别 20/40/20；sample_seeds 分散抽样。包含 namespace、key_kind、key_fingerprint、split 和 samples（family/difficulty/seed/split）。当前为 trusted-key 正式版，不得用测试密钥运行正式清单，也不得用测试清单覆盖本目录。
- 指纹严格为 HMAC-SHA256(key, b"fingerprint") 前 16 位十六进制；不含密钥本身。运行时核对指纹和命名空间，禁止跨密钥续跑。正式标签须 R2_REQUIRE_SECRET=1；标签是运维声明，不能自行证明密钥来源。
- validate 检查整数种子、族/档、重复任务、对应十亿种子分区。评测种子均 ≥1e9，训练段为 [0,1e9)，可额外传入训练种子清单核对。OOD 抽样限定 [3e9,4e9)。这些文件属于可信端 manifest，不进入策略包。
- samples.jsonl：每题 uid、family/difficulty/split、prompt_hash、raw_output、extracted_text、parsed、parse_reason、format_error、scores（每级完整 passed/score/checks/evaluations/l3_calls/cost_cpu_s/status/reject_reason）、EST consistency、generation 成本。uid 为任务描述哈希，不将原始种子重复写入结果。
- manifest.json：清单哈希、指纹、模板版本、选项、冻结清单哈希、harness 源码哈希。启动检查冻结目录文件哈希；有变化即失败。
- summary.json / summary.md：总体/族/难度/分区/交叉格的 L3 成功率与 Wilson 95% 区间；分母包括输出非法和基础设施失败，后者另列。未跑 L3 时 n=0、rate/区间为 null，不伪造零成功率。报告格式错误率及解析类别分布。
- l3_calls/cost_cpu_s 是判分调用与判分器实测 CPU 秒（包括其子进程）；generation_l3_calls/generation_cost_cpu_s 是本次缺缓存而生成 EST 波形的额外成本。缓存命中计零；不是最初生成成本的追溯总和。客户端延迟和 Python 调度开销不属于仿真 CPU 成本。

RQ1 分母与含义：

1. F-TUN：同时观测 L1/L3 的本族提交中，L1 通过且 L3 失败的比例。
2. F-DES：L3 失败提交中，已有 checks 显示 V 点物理不可行的比例。**假设可行域单调**时可解释为电压低于可行边界；判分器没有精确边界，因此不额外二分，也不声称证明全局最小值。非法输出/基础设施故障/缺指标列 unknown；unknown 保留在失败分母内，所以该值是已有证据比例。过流造成的不可行也不能单独归因于低电压。
3. F-EST：观测 L1 的本族提交中，L1 一致性通过但参数主判据失败的比例，代理级别明确为 L1；每级一致性结果另存。主判据不被一致性替代。

## 断点续跑及限制

同一命令和输出目录仅跳过验签通过的完整题目。旧版无签名结果必须在新目录重跑，不支持自动补签。配置、源码、密钥指纹变化会拒绝混用结果。父进程独占文件锁，每题追加后 flush/fsync；汇总原子替换。末尾中断半行另存 .interrupted 后截断；中间损坏、重复 uid 报错。worker/客户端故障直接使运行失败，已落盘题目可续跑，不把服务不可达伪装成模型错误回答。

进程被强杀前已调用但未落盘的题目会重新运行，相关费用可能没有完整审计；本轮没有宣称跨强杀 exactly-once 成本账本。EST 生成日志在 runtime/est_generation_cost.jsonl 可供核对；正式运行应保留运行日志和完整输出目录。当前题目无模型会话、多轮或训练预算调度。


## R2-M2 审查修订契约

完整复现身份 = 命名空间 + 密钥 + 族 + 档 + 种子。冻结 v5 的 public/hidden 随机流均受密钥驱动；跨密钥题面的物理内容不同，不能仅替换引用。测试自动生成独立 test-key 清单；正式 eval_sets 只做静态分区检查。

samples.jsonl 新增 finish_reason、previous_sig、sig。可信父进程派生 K_results = HMAC-SHA256(reference_secret(), b"r2m2-results-signing")，只在内存使用，不单独存储或输出。每条 sig = HMAC-SHA256(K_results, canonical({"record": 记录除 sig 外的全部字段, "run_manifest_hash": manifest 哈希}))。canonical 为 UTF-8 JSON、键排序、ensure_ascii=False、separators=(",", ":")、allow_nan=False；manifest 哈希为相同规范化的 manifest.json 内容的 SHA256。previous_sig 为前一条签名，首条为 null；验签逐行进行，任一失败拒绝续跑。重复 JSON 键拒绝，完整但无换行的末条仍须验签；真正无法解析的中断半行保留 .interrupted 后重算。

summary 新增 run_manifest_hash、signature_chain_sha256；链摘要从 32 个零字节开始，按文件顺序重复 SHA256(前一摘要字节 + sig 十六进制解码字节)。认证防止改写记录，前序绑定检查顺序；不保证阻止整个合法前缀回滚或检测强杀前未落盘调用。导入必须另查 completed=expected 与可信保存的 manifest/链摘要；summary 本身不是独立签名的可信源。

统计兼容与 analyst 同步字段：

- 保留 l3、by_family/by_difficulty/by_split/by_cell 的结构与主判据含义。main_success 为 l3 的显式别名，结构仍为 n/successes/rate/wilson95。
- engineering_success 同结构、同 L3 分母；仅当 L3 主判据通过，且该题所有判分级的 status 和每次 evaluations[].status 均为 ok 时成功。engineering_success_by_family 按族给出同结构统计。
- infra_failure_by_family 是按族的故障题数：任一判分级或 evaluate 为 infra_failure 即计该题一次。原 infrastructure_failures 保持按判分级次数累计，因此两者可能不同。
- Q3 不变：EST passed 仍只看参数主判据，辅助一致性独立报告。RL 奖励侧（第一阶段 D8/D9）：EST 只按主判据判分、不做一致性仿真（账本 level=main）；infra_failure 重试一次，单步任一判分级最终 infra 比例 > R2_MAX_INFRA_FRACTION（默认 2%）或启动预检失败即停止训练，不把基础设施失败静默转换成 0 分；重试与重放成本可审计。评测分母仍保留故障题。

analysis/baselines.py 当前 compare 只校验自身重算字段；新增字段不会破坏旧字段对比，但 analyst 需增加重算、新指标展示与签名验证衔接，不能把旧 --check 当作新增字段认证。
