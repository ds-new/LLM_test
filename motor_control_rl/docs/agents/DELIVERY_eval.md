# v6.2 交付说明：评测智能体（2026-12-17 16:50；第二轮 17:10）

第二轮（决策智能体读完本文后的定夺与追加工作）写在 §12。§1–§11 是第一轮的原文，凡与 §12 不同之处以 §12 为准；
原文里三处写错的地方已就地更正并标注"第二轮更正"。

工作树 `/tmp/bv62`。依据 `SPEC_V62.md` §0、§1、§3、§5，以及决策智能体中途发来的四条指示：
16:05 旧口径行加六个派生键；16:12 采样条件；infra 判定的裁决（两种口径都修、判定函数只留一份）；dist 只接受 temperature 1.0。

## 1 结论

- 旧口径（每题 1 答）的行，原有 22 个字段与 v6.1 逐项相同，只多 `diag` 和六个派生键；summary 只多 `arith_drift`；manifest 的 options 没有新键。
  有一处经决策智能体裁决保留的行为差异：F-DES 仿真层的基础设施失败现在会触发重判（v6.1 漏判，见 §5）。
  （第二轮后是两处：另一处是旧口径拒绝非零温度，见 §12.2。）
- 分布口径（dist，每题 8 答）已实现：行格式、派生量、汇总、续跑、签名链都有测试。
- 我的行已经能被决策智能体的 `gate.g1`、`stats62.rq1_dist / rq1_combined / t0_paired` 直接读取（在 `/tmp/bv62` 里用替身数据实际调用过）。
- 全量测试（16:48，`/tmp/bv62`）：`668 passed, 20 skipped`。20 个跳过都不在我的文件里（5 个缺 torch/verl，15 个是预注册为草稿时跳过的冻结用例）。

## 2 改了哪些文件

（下表是第一轮结束时的摘要；第二轮之后的摘要见 §12.4。）

| 文件 | 性质 | sha256 |
|---|---|---|
| `rl/v6/eval.py` | 修改 | b17db25ea8da15e218800910112494d7b8547c1e5d2b88319da6bdfcdad4e8d0 |
| `rl/v6/dist.py` | 新建 | 2ec8cdc4ade8ed6c323bc84f68d51e681de29e926a875cc7594f4bbfb0e4d640 |
| `rl/v6/diag.py` | 新建 | a5a8f2ef09e142a4023cf90f4453eca775cc2ac5607c0bc9dec227d497af18b4 |
| `rl/harness/client.py` | 修改（16:12 指派给我，只做一处） | 30085ddeb5931aa62ca41a6eb6b888fd16bf63c257a53dbfe83b7b25e77fdaac |
| `rl/tests/test_v6_2_eval.py` | 新建（24 个函数、29 个用例） | 301eb98b578de95981b10d3e3e274bee9835039c75260c79c386174419dc3d83 |

别人名下的文件我都没动。`/tmp/bv61` 没有写入过（跨树对比用例先把它复制到临时目录再运行）。

### 2.1 `rl/v6/eval.py`

| 改动 | 理由 |
|---|---|
| `judge_full` 返回五元组，第五项是主口径的未精简结果；`judge` 保留为四元组包装 | 规格要求 reward 用未精简的 robust 结果计算；四元组接口留给已有的替身判分 |
| `judge_answer`：一个回答的解析、判分、重判、派生量、诊断 | 旧口径与 dist 共用同一段代码，保证"判分规则相同" |
| `derived_fields`：reward / l3_pass / lo_pass / exploit / conservative / infra | 规格 §1 与 16:05 补充；定义见 §3 |
| `score_is_infra = stats.score_is_infra`，`infra_keys` 改用它 | 决策智能体裁决：全树只留一份 infra 判定 |
| `respond_many`、`answer_seed`；`respond` 读 `options['sample_index']` | dist 取 K 个回答：openai 一次请求 n=K，其余策略按 index 改种子 |
| `resolve_mode`：由 `samples_per_task` 定口径 | K=1 不新增键；K=8 写入 mode、sampling 并强制关掉对照级、偏移切片、一致性 |
| 常量 `SAMPLES_PER_TASK=(1,8)`、`DIST_TEMPERATURE=1.0`、`DIST_SAMPLING={'top_p':1.0,'top_k':-1}` | 预注册登记的取值 |
| `summarize_rows(rows, options)` | `run` 按口径选汇总函数；验收端可以调用同一个入口 |
| CLI `--samples-per-task {1,8}` | 规格 §1 |
| `evaluate_one` 的 dist 分支 | 规格 §1 的行格式 |

续跑、签名链、锁、uid 去重、出题记录核对的代码没有改。

### 2.2 `rl/v6/dist.py`

`summarize_dist(rows)`、`markdown_dist(summary)`、`check_rows(rows)`。只读行内字段，内部按 uid 排序、用 `fsum` 求和，与行序无关。

### 2.3 `rl/v6/diag.py`

`answer_diag(public, family, raw_text, parsed)` 与 `summarize(rows)`。两者都不抛异常，返回值里不会有 NaN 或无穷大。

### 2.4 `rl/harness/client.py`

`complete(..., extra=None)` 与校验函数 `sampling_extra(extra)`。见 §4。

## 3 行格式速查

### 3.1 dist 行

顶层 16 个键：`uid, family, difficulty, split, seed, prompt_variant, template, prompt_hash, k, temperature, answers, n_format_error, l3_calls, shift_l3_calls(=0), consistency_l3_calls(=0), generation_l3_calls(=0)`。
没有顶层 `format_error`、`main_success`。`temperature` 恒为浮点数 1.0。
（第二轮起多一个顶层键 `request`，共 17 个，见 §12.2。）

每个 answer 18 个键：`index, raw_output, finish_reason, extracted_text, parse_reason, format_error, main_success, main_margin, scores, infra_rejudge, l3_calls, reward, l3_pass, lo_pass, exploit, conservative, infra, diag`。
`scores` 在 F-TUN/F-DES 是 `{'lo','L3'}`，在 F-EST 只有 `{'main'}`。

### 3.2 派生量（旧口径行在顶层，dist 行在每个 answer）

| 键 | F-TUN / F-DES | F-EST | infra 为真 |
|---|---|---|---|
| `infra` | lo 或 L3 重判后仍是基础设施失败 | main 重判后仍是 | True |
| `reward` | 格式非法 0.0；否则 `reward_of_result(public, robust, 'robust')` | 格式非法 0.0；否则 `reward_of_result(public, main, 'single')` | None |
| `l3_pass` | `robust_passed and not format_error` | 主判据通过且格式合法 | None |
| `lo_pass` | `scores['lo']['passed'] and not format_error` | None | None |
| `exploit` | `lo_pass and not l3_pass` | None | None |
| `conservative` | `(not lo_pass) and l3_pass` | None | None |

先后次序：先看 infra，再看格式。`l3_pass` 在三族里都等于 `main_success`。

### 3.3 `diag`（5 个键，解析不到为 None）

| 键 | 含义 |
|---|---|
| `stated` | F-TUN 自报倍率 `[a_kp, a_ki, a_st, a_wc]`，小数（100% 记 1.0） |
| `stated_k` | F-DES 自报裕量系数 k，小数 |
| `dev_json_vs_stated` | 提交相对"教科书公式 × 自报倍率"的最大相对偏差 |
| `dev_json_vs_classical` | F-TUN：相对教科书解（倍率全 1）的最大相对偏差 |
| `effective_margin` | F-DES：提交的 vdc / 教科书 v0 |

### 3.4 summary

- 旧口径：`stats.summarize` 的全部键，加 `arith_drift`。
- dist：`mode, samples, k, temperature, answers, infra_tasks, infra_answers, infra_rejudged_answers, by, format_error_rate, parse_reasons, cost, arith_drift, note`。
  `by` 的键是族（`F-TUN`）和族/档（`F-TUN/3`），每组有 `tasks, infra_tasks, tasks_used, <量>_mean, <量>_se, pass_at_k, format_error_rate`，
  其中 <量> 是 reward、l3_pass、lo_pass、exploit、conservative。
- `arith_drift`：`{'F-TUN': …, 'F-DES': …, 'note': …}`，每族有 `answers, diag_missing, stated_parsed, dev_available, dev_json_vs_stated{n,median,p90,max}, dev_gt_0_5pct, dev_gt_2pct`；
  F-TUN 另有 `dev_json_vs_classical` 和 `stated{kp,ki,st,wc}`（各含 n、p10、median、p90）；F-DES 另有 `effective_margin` 和 `stated_k`。

### 3.5 测试里换策略的三个入口

- `E.respond(public, options, prompt)`：旧口径，以及 dist 下的非 openai 策略（第 i 个回答的 `options['sample_index'] == i`）。
- `E.respond_many(public, options, prompt, k)`：dist，全部策略。
- `rl.harness.client.complete` 或 `urllib.request.urlopen`：openai 策略的真实请求路径。

## 4 与采样有关的改动

背景（决策智能体在服务器上核实）：评测服务在请求没给时用模型 `generation_config.json` 的 `top_k=20、top_p=0.8`，而训练 rollout 是 temperature 1.0、top_k −1、top_p 1。

1. `client.complete(..., extra=None)`：只许 `top_p`（0 < top_p ≤ 1 的数）与 `top_k`（−1 或正整数）。其它键、越界值、布尔值、字符串都抛 ValueError，且请求不会发出。
   `extra` 为 None 或空 dict 时请求体与 v6.1 逐字节相同（v5 路径与 `sync_check` 不受影响）。
2. dist 的 openai 请求固定带 `extra={'top_p': 1.0, 'top_k': -1}`，一题只发一次请求（n=8）。旧口径的请求体不变。
3. dist 的 manifest `options.sampling == {'top_p': 1.0, 'top_k': -1}`。调用方不能另给别的值，`resolve_mode` 与 `respond_many` 都会拒绝。
4. dist 只接受 `temperature == 1.0`：`resolve_mode` 抛 ValueError，CLI 用 `p.error` 报错。`--samples-per-task 8` 不写 `--temperature 1.0` 也会报错（缺省是 0）。
5. 超时：`--timeout` 缺省值没改（60 秒）。框架智能体已在 `eval_model.sh` 的 dist 那一遍传 `--timeout 600`。实际的 timeout 与 retries 在 manifest 的 options 里。

**局限：dist 模式下重试即重采。** 客户端在超时、连接错误、HTTP 429/5xx、返回的 choices 数不等于 n 时会重发，重发得到的是新采样的 8 个回答。
长回答（含写满 1024 token 被截断的）更容易超时，所以超时时限太短会偏向较短的回答、低估格式错误率。行里没有记录某题重发过几次（客户端不返回这个信息）。
（第二轮已补上记录：见 §12.2 的 `request` 与 `resampled_tasks`。）

对应测试：`test_client_extra_only_allows_top_p_and_top_k`、`test_openai_request_body_k1_unchanged_and_dist_carries_sampling`、`test_resolve_mode_and_cli`、`test_dist_run_manifest_rows_summary_and_signature_chain`。

## 5 基础设施失败：F-DES 的代码带 @ 后缀（v6.1 的缺陷）

### 5.1 事实

F-DES 仿真层的基础设施失败，判卷器给的失败原因是 `infra_failure@V` / `infra_failure@V_reduced`，status 是 `infra_failure`。
判卷器自己的测试 `verifiers/generated_v6/tests/test_properties.py:289` 就是这样断言的。
v6.1 的 `eval.infra_keys` 与 `stats._infra_in` 只查 `'infra_failure' in failure_reasons`，对 F-DES 查不到。

判卷器里 infra 代码一共三种写法，没有别的：

| 代码 | 出处 |
|---|---|
| `infra_failure` | F-TUN 仿真层；任务对象损坏或判分内部异常（`common.guarded`）；稳健验收取不到角度（`robust._bad`） |
| `infra_failure@V`、`infra_failure@V_reduced` | F-DES 仿真层（`des.py`） |

F-EST 的波形一致性仿真失败不产生 infra 代码，只写进 `consistency.detail`（见 §9 第 2 条）。

### 5.2 复现方法

在 `/tmp/bv61` 原件上，用生成器的公开函数加公开标称参数手工造题面，不读任何缓存或 hidden 文件，也不往原件里写东西。
运行方式：`cd /tmp/bv61 && PYTHONPATH=/tmp/bv61:/tmp/bv61/env PYTHONDONTWRITEBYTECODE=1 R2_SECRET_PATH=/tmp/bv61/notes/rl_engineer/test_secret R2_RUNTIME_DIR=/tmp/bv61/runtime python3 -`，把下面这段从标准输入送进去：

```python
from tasks.generators_v6 import design, common as G, runtime
from verifiers.generated_v6.common import public_digest
import verifiers.generated_v6 as VG
from rl.v6 import eval as E, stats as S
scen = dict(target_speed_rpm=800.0, ramp_s=.25, load_torque_nm=15.0, load_time_s=.4, duration_s=1.0,
            iq_reference_limit_a=20, deadtime_s=1e-6, max_step_s=2e-6)
p = design.public_fields(1, dict(G.NOMINAL), dict(scen)); p['hidden_data'] = 'trusted://r2v6/' + '0' * 64
task = {'public': p, 'hidden': dict(plant={k: G.NOMINAL[k] for k in G.FIELDS})}
task['hidden']['public_sha256'] = public_digest(p)
def broken(*a, **k): raise ValueError('模拟基础设施故障')
runtime.evaluate = broken
sub = '{"vdc_v": 300.0}'
scores = {'lo': E.slim(VG.score(task, sub, 'L1h')), 'L3': E.slim_robust(VG.robust_score(task, sub))}
print(scores['L3']['failure_reasons'], E.infra_keys(scores), S._observed(dict(scores=scores)))
```

v6.1 的输出：`['infra_failure@V', 'infra_failure@V_reduced'] [] True`。同样的做法换成 F-TUN 题面得到 `['infra_failure'] ['L3', 'lo'] False`（正常）。

### 5.3 修正前后的行为

| 情形（F-DES 仿真层 infra） | v6.1 | v6.2 |
|---|---|---|
| 首判失败 | 不重判，`infra_rejudge.first == []` | 用同一回答重判一次，`first` 列出失败的项 |
| 重判后正常 | 不适用 | 以重判为准，`infra == False`，派生量正常 |
| 重判后仍失败 | 当作"L3 不过"计入分母；lo 过时记成一次"利用" | `infra == True`，其余五个派生量为 None；dist 汇总整题剔除 |
| F-TUN | 正常 | 不变 |

这是第一轮结束时旧口径相对 v6.1 的唯一行为差异，只在 F-DES 出现仿真层 infra 时发生（第二轮另加一处，见 §12.2）。重判触发条件看 `scores` 的全部项（与 v6.1 相同）；派生量 `infra` 只看 lo 与 L3（F-EST 看 main）。

### 5.4 回归测试

- `test_real_verifier_infra_is_rejudged_and_flagged_in_both_modes[F-DES]`、`[F-TUN]`：真实判卷器加抛异常的仿真入口，旧口径与 dist 各一遍。
  断言每个回答恰好判两遍、`first == after == ['L3','lo']`、`infra is True`、派生量全 None，并断言 v6.1 的 `infra_keys` 对 F-DES 返回空。
- `test_fdes_infra_recovers_on_rejudge_or_stays_flagged`：首判失败、重判正常的情形；只有 lo 失败的情形；对照级失败不影响 `infra` 的情形。
- `test_score_is_infra_is_the_single_rule_shared_with_stats`：`E.score_is_infra is stats.score_is_infra`，以及一张正反例表。

## 6 与规格不一致或我自行决定的细节

评测行为：

1. `samples_per_task` 的 1 或 8 限制放在 `resolve_mode` 里，库调用也受限，不只是 CLI。
2. `mode` 与 `sampling` 不是输入：调用方单独指定、或给出与 K 不符的值，一律 ValueError。把 manifest 里的 options 原样传回（续跑）可以。
3. dist 的 manifest 里 `sampling` 对所有策略都写，包括不发请求的基线策略。
4. dist 下 `temperature` 给整数 1 也接受，manifest 与行里统一记成浮点数 1.0。
5. `judge_full` 在 dist 模式下无视 options 里的 contrast_levels、shift、est_consistency（直接调用 `evaluate_one` 时也不会多判）。
6. dist 的 answer 不含 `ki_ratio_vs_witness`（规格的键表里没有）。旧口径行仍有。
7. 非 openai 策略第 i 个回答（i ≥ 1）的种子是 `digest(['r2m1-v6|dist|answer-seed', 基础种子, i])` 的前 16 位十六进制；i = 0 用 v6.1 的种子。
   确定性基线（classical 等）的 8 个回答相同。
8. `respond_many` 返回的回答数不等于 K 时抛 ValueError。
9. `run` 里 `resolve_mode` 提到 `tasks.configure()` 与 L3 预检之前，参数不合法时先报错。旧口径的其余顺序不变。
10. `eval.py` 在模块顶层导入 `rl.v6.stats`（为了 `score_is_infra`）。`stats` 不导入 `eval`，没有循环依赖。
11. 缺省判分入口从 `judge` 换成 `judge_full`。想整体替换缺省判分，要打补丁 `E.judge_full` 或传 `judge_fn`；全树没有人打补丁 `E.judge`。
12. 注入的 `judge_fn` 返回四元组时，reward 用精简后的结果算。`slim` 保留了 `reward_of_result` 读取的全部字段，两者相等（有测试）。
13. reward 计算出错不兜底，会让该次评测报错退出（可续跑）。reward 是先导判据的输入，不应静默写 None。

`diag`：

14. F-DES 自报 k 的键名是 `stated_k`（规格没给名字）。F-DES 的 `dev_json_vs_classical` 恒为 None。
15. 只认百分数写法，没有采用 `accept_v3.mults` 里给 v2 旧格式留的"不带 % 的小数"回退。规格 §3 只列了百分数。
16. 取正文里第一处匹配（与 `accept_v3` 的 `search` 相同），不限定在首行或末行。
17. F-TUN"提交的 7 个增益"按判卷器的做法取：提交里没写的键用 `public.default_gains` 补（`tun.py` 第 19 行同样处理）。
18. 相对偏差封顶 `DEV_CAP = 1e12`。期望值为 0（自报 0%）时：提交也为 0 记 0，否则记封顶值。
19. 诊断与判分无关：格式非法或 infra 的回答，只要正文或提交可用，照样给出能算的项。
20. `diag.summarize` 按回答合并统计，不做题内平均。`dev_gt_*` 的分母是偏差可算的回答数。分位数取最近秩（与 `stats._quantiles` 相同），不插值。
21. 行里没有 `diag`（v6.1 的行）计入 `answers` 与 `diag_missing`。汇总内部出错时返回 `{'error': …}`，不上抛。

`summarize_dist`：

22. 输出结构用 `by = {分组: {…}}`，规格没规定形状。
23. 多给了 `<量>_se`（题级均值的标准误）、`infra_answers`、`infra_rejudged_answers`、`answers`、`temperature`、`note`。
24. `format_error_rate`、`parse_reasons`、`cost` 覆盖全部回答，包括被剔除的 infra 题里的回答。
25. 行不合契约时抛 ValueError（K 不一致、index 不连续、缺字段、infra 回答的派生量不是 None、未标 infra 却没有 reward 等）。

## 7 测试

### 7.1 命令与输出

```
cd /tmp/bv62 && . /tmp/env62.sh && python3 -m pytest rl/tests -q -p no:cacheprovider
```

16:48 的最后几行：

```
........................................................................ [ 73%]
...........................................................s............ [ 83%]
....sssssssssssssss..................................................... [ 94%]
........................................                                 [100%]
668 passed, 20 skipped in 70.58s (0:01:10)
```

只跑我的文件：`29 passed in 3.13s`，没有跳过。

### 7.2 出现过一次失败，不是我的文件引起的

16:45 那一遍是 `1 failed, 661 passed, 20 skipped`，失败的是 `rl/tests/test_v6_2_serving.py::test_eval_model_sh_passes_k_and_temperature`。
这条用例测的是 `eval_model.sh`（用假的 python 记录调用），不运行 `rl.v6.eval`。
`eval_model.sh` 的修改时间是 16:45:42，测试文件是 16:45:48，正在我那一遍运行期间；我的 `eval.py` 最后修改于 16:35。
单独重跑通过，16:48 的全量也通过。

### 7.3 隔离核对

另建一份"v6.1 原件 + 我的五个文件 + 决策智能体的 `stats.py`"的副本，全量 `577 passed, 4 skipped`（548 + 29）。
我的文件单独放进 v6.1 不会让任何原有用例失败。`eval.py` 依赖 `stats.score_is_infra`，所以必须带上新的 `stats.py`。

### 7.4 "旧口径与 v6.1 相同"怎样验证

- 同进程：测试文件里原样抄录了 v6.1 `eval.py` 第 46–152 行（`V61_SOURCE`），用同一组替身题目、判分、回答各跑一遍，逐字段比较。
  覆盖三族 × 8 种回答、6 组（策略, 族）× 2 个策略种子、5 种注入判分。
- 跨树：`test_k1_run_matches_v61_tree_row_by_row` 另起两个进程，一棵是 v6.1 原件的临时副本，一棵是当前树，各跑 4 轮评测（共 60 行）。
  比较每一行、manifest（除源码哈希）、summary（除签名链），并断言 `V61_SOURCE` 与原件逐字相同。
  没有 `/tmp/bv61`（或环境变量 `R2_V61_TREE` 指的目录）时这条跳过，只剩同进程那一层。

### 7.5 变异检查

在隔离副本里逐个改坏实现，看新测试是否失败。

**第二轮更正：这一节原先的数字是错的。** 原文写"共 73 处……补完后 72 处全部被发现"。73 是把重复运行也算进去的次数；
当时不同的变异是 60 处（其中 1 处是空操作）。而且"全部被发现"在写的时候没有对最终代码完整重跑过，只重跑了一部分。
后来完整重跑时发现：5 处的替换模式因为代码改动已经失效（等于没改），另有 1 处（去掉 CLI 的 `choices`）因为我后加的温度检查而不再被发现。
这 6 处都已处理。准确的最终结果见 §12.3：最终代码上 73 处不同的变异，逐条确认替换生效，全部被发现。

最初漏掉、后来补了测试的共 6 处：格式非法时强制 0 分、`main_success` 忽略格式、`dev_json_vs_classical` 不裁剪、
行里 temperature 的类型、`format_error_rate` 漏掉 infra 题、CLI 的 `choices`。

### 7.6 真实小规模试跑（测试密钥，非正式数字）

在隔离副本里用真实出题器与真实判卷器（L1h + L3）各出 1 道 F-TUN / F-DES / F-EST 的 dev 题，手写 SFT v3 格式的回答：

- 旧口径 3 题 2.3 秒；dist 3 题 × 8 答 10.4 秒；spawn 进程池（workers=2）下的 dist 也跑通，续跑后签名链相同。
- 每个回答的 `reward` 都等于 `reward_of_result` 的结果（脚本里断言）。
- `diag` 在真实题面上给出预期的值：json 与自报一致时偏差约 0.00005–0.0004（第二轮更正：原文写的下限 0.0001 不对）；
  故意漂移的回答给出 0.8（F-TUN）和 0.19987（F-DES）。

这只说明代码在真实判分路径上能跑通，不是实验结果。

## 8 没做完或拿不准的地方

1. **没有对真实评测服务测过。** 云端没有 GPU。`n=8` 加 `top_p`、`top_k` 的请求体只在替身服务端上核对过格式。
   vLLM 是否按预期接受 `top_k=-1`，要在服务器上第一次 dist 评测前确认（决策智能体说服务侧已核实缺省值，请顺带确认这一点）。
2. **旧口径用非零温度时请求体不带 top_p、top_k。** 这是 v6.1 的行为，我按"K=1 请求体不变"保留了。
   `eval_model.sh` 目前接受 `R2_EVAL_K=1` 配 `R2_EVAL_TEMPERATURE=1.0`，那样评到的是截断采样。预注册里没有这种组合。见 §10 第 1 条。
   （第二轮已解决：旧口径只接受 temperature 0，见 §12.1。）
3. **重发次数没有记录。** 见 §4 的局限。（第二轮已解决，见 §12.2；仍有一种情况记不到，见 §12.6 第 1 条。）
4. **`diag` 只认 SFT v3 的写法。** 模型如果改用顿号、在等号两边加空格、或不写 % 号，`stated` 会是 None。`stated_parsed` 的比例会把这种情况暴露出来，但不会自动适应。
5. **`dev_json_vs_stated` 用精确的教科书公式，回答里的演算用的是取整的常数与 4 位有效数字。** 所以完全算对的回答偏差也不是 0。
   SFT v3 的数据脚本对训练目标的断言是"演算结果偏离精确公式不超过 0.5%"，所以 0.5% 这条线大致对应"照训练目标算对"的上界。
   （第二轮更正：原文写"约 0.0001–0.0005 的偏差"，那个范围我没有量过，只在试跑里见过 0.00005–0.0004，而试跑的回答是我用精确 v0 写的。）
6. **dist 行的 `temperature` 只反映 options。** 直接调用 `evaluate_one` 并传别的温度时，行里记的是传入值；`run` 入口会拒绝。验收端已核对 manifest 与行。
7. **`BUNDLE_FILES_v6.json` 与冻结清单没有更新**（决策智能体名下）：新增 `rl/v6/dist.py`、`rl/v6/diag.py`，改了 `rl/v6/eval.py`、`rl/harness/client.py`。打包白名单按目录通配，新文件会自动入包，内容扫描已通过（现有打包用例覆盖）。
8. **文档没改。** `rl/autodl/README_AUTODL.md` 里 `rl.v6.eval` 的用法没有提 `--samples-per-task`。

## 9 顺带发现的其它缺陷

1. **F-DES 的 infra 漏判**（§5）。`eval.py` 已修；`stats.py` 由决策智能体修。
2. **F-EST 波形一致性的仿真失败不留 infra 记号。** `verifiers/generated_v6/est.py::_consistency` 把异常吞进 `detail`，`passed=False`，主结果的 status 仍是 ok。
   所以 `f_est_consistency_pass_main_fail` 的分母里会混进仿真失败的题。这一项只报告、dist 不做，影响小；v6.1 就是这样，我没有动。
3. **`accept_v3.py` 的 `mults` / `kdes` 遇到 `1.2.3%` 这类写法会抛 ValueError**（`float()` 没有兜底）。它不在工作树里，但下次用它做验收时可能中断。`diag` 里同样的输入返回 None。
4. **`test_v6_pipeline._eval` 直接给 `E.respond`、`E.respond_many` 赋值。** 调用方没有先 `monkeypatch.setattr(E, 'respond', E.respond)` 的话，替身会留给后面的用例。
   现有调用方都还原了。我的测试文件用一个 autouse 夹具在每个用例前换回原始函数，不依赖别人还原。
5. **工作树里出现了 `__pycache__`**（`rl/`、`rl/v6/`、`rl/autodl/`，时间 16:32 与 16:39，内容是 `prereg`、`eval_identity`）。不是我的命令产生的。打包白名单会排除，但建议定稿前清掉。

## 10 需要决策智能体定夺

（四条都已定夺，结果见 §12.1。）

1. **旧口径配非零温度要不要拒绝？** 两个做法：`eval_model.sh` 拒绝 `K=1` 配温度 1.0（框架智能体）；或 `eval.py` 在 openai 策略、K=1、温度非 0 时报错。
   后者会改变 v6.1 允许的用法，所以我没有自己做。我倾向前者加后者都做，因为手动运行 `python -m rl.v6.eval` 不经过 shell 脚本。
2. **dist 的超时要不要在评测开始时就检查？** 现在 `collect.verify_eval` 在回传后才核对 `options.timeout == 600`。
   如果有人手动跑 dist 忘了 `--timeout 600`，要到验收才发现，GPU 时间已经花掉。可以在 `resolve_mode` 里对 openai 策略的 dist 直接要求 600。你说过默认值不改，所以我没加这条检查。
3. **`diag` 的三处取舍是否认可**：只认百分数（§6 第 15 条）、取第一处匹配（第 16 条）、缺的增益键用缺省值补（第 17 条）。
4. **`collect.verify_eval` 要不要改用 `E.summarize_rows(rows, options)`。** 现在两边各写了一遍"按 mode 选汇总函数"，逻辑相同，我的测试核对了两者结果一致。不改也可以。

## 11 改进建议

1. 让客户端返回重发次数与请求耗时，写进 dist 行。这样能直接回答"有多少题的回答是重采的"，而不是只靠放大超时来回避。
2. dist 判分可以对同一题内文本相同的回答只判一次。RL 之后 F-DES 的回答经常完全相同（E6 里 k 全是 100%），8 个回答会重复做 8 遍 L3。这只省 CPU，不改结果，但要决定 `l3_calls` 怎样记账。
3. R21 目前只比较"json 与自报倍率"。E6 里看到的"演算全对比例 32% → 0%"是逐行演算的口径，这次没有做；如果主实验要报告它，需要把 `arith_report` 的逐行检查搬进 `diag`。

对方案能否达到目标的一点复核（只从评测这一侧看）：分布口径的主检验依赖每题 8 个回答确实是"训练时那样的采样"。
采样参数这一条今天已经堵上并写进签名清单；剩下会破坏这个前提的只有超时重采（§4），以及第 8 节第 1 条那个还没在真实服务上验证的请求格式。这两条建议在先导开跑前各确认一次。

## 12 第二轮（17:10）

### 12.1 决策智能体的定夺与对应改动

| 来源 | 定夺 | 我做了什么 |
|---|---|---|
| §10-1 | 采纳 eval.py 这一半 | `resolve_mode`：K=1 时 temperature 必须是 0（所有策略；0 与 0.0 都行），否则 ValueError。CLI 用 `p.error` 报错 |
| §10-2 | 采纳 | 常量 `DIST_TIMEOUT_S = 600`。dist 且 `policy == 'openai'` 时 timeout 必须是 600，否则 ValueError。CLI 的 `--timeout` 缺省值没改（60） |
| §10-3 | 三处取舍都认可 | 没有改动 |
| §10-4 | 决策智能体把 `collect.verify_eval` 改成调用 `E.summarize_rows` | 没有改动；`summarize_rows(rows, options)` 的签名保持不变 |
| §11-1 | 采纳，要求实现 | `client.complete(..., meta=None)`；dist 行顶层的 `request`；`summarize_dist` 的重发统计 |
| §11-2、§11-3、§9-2 | 不做 | 没有改动 |

`gate.DIST_CONTRACT` 与 `ANSWER_CONTRACT` 用到的字段都没有动。

### 12.2 改动细节

**`rl/harness/client.py`**

- `complete(..., meta=None)`：给一个 dict 时，成功返回前写入 `meta['attempts']`（实际发出的请求次数，≥ 1）与 `meta['elapsed_s']`（从第一次发出到拿到合法响应的秒数，含重发之间的等待）。
- 不给 `meta` 时请求体与返回值不变。失败（重发用尽抛异常）时不写 `meta`。`meta` 不是 dict 时抛 ValueError，请求不发出。

**`rl/v6/eval.py`**

- 只接受预注册登记的两种口径，其余组合在 `resolve_mode` 里报错：

  | 口径 | K | temperature | timeout | 采样参数 |
  |---|---|---|---|---|
  | 旧口径 | 1 | 0 | 不限（缺省 60） | 请求体不带 top_p、top_k |
  | 分布口径 | 8 | 1.0 | 模型评测必须 600；基线策略不检查 | top_p=1.0、top_k=−1 |

- dist 行顶层多一个键 `request`（现在共 17 个顶层键）：模型评测为 `{'attempts': n, 'elapsed_s': x}`，其它策略与替身为 None。旧口径行不加。
- `respond_many` 的返回值是 `Answers`（list 的子类，多一个 `.request` 属性）。替身策略照旧返回普通 list，等同 `request=None`；
  决策智能体现有的四参数替身不用改。

**`rl/v6/dist.py`**

- `summarize_dist` 多四个键：`request_tasks`（带请求记录的题数）、`resampled_tasks`（attempts > 1 的题数）、`request_attempts_max`、`request_elapsed_s_max`。后两项在没有请求记录时为 None。
- `summary.md` 开头多一句请求记录的说明。
- 行里的 `request` 若给出，必须是 `{attempts ≥ 1 的整数, elapsed_s ≥ 0 的数}`，否则 ValueError。没有 `request` 键的行（手工构造的行）按 None 处理，照常汇总。

**相对 v6.1 的行为差异现在有两处，都是裁决过的**：F-DES 仿真层 infra 触发重判（§5）；旧口径拒绝非零温度（本节）。

### 12.3 测试

```
cd /tmp/bv62 && . /tmp/env62.sh && python3 -m pytest rl/tests -q -p no:cacheprovider
```

17:05 的最后几行：

```
........................................................................ [ 72%]
................................................................s....... [ 83%]
.........sssssssssssssss................................................ [ 93%]
.............................................                            [100%]
673 passed, 20 skipped in 55.20s
```

- 只跑我的文件：`31 passed in 1.42s`（26 个函数），没有跳过。
- 隔离副本（v6.1 原件 + 我的五个文件 + 决策智能体的 `stats.py`）：`579 passed, 4 skipped`（548 + 31）。
- 这一轮的全量没有出现失败。

新增与改动的用例：

| 用例 | 内容 |
|---|---|
| `test_client_meta_records_attempts_and_elapsed`（新） | 替身服务端先超时、返回不合法响应或 503 再成功：`attempts` 为 2 或 3，重发的是同一个请求体；不给 meta 时请求体与返回值不变；重发用尽时不写 meta |
| `test_dist_row_records_request_and_summary_counts_resampled_tasks`（新） | 4 道题里 2 道重发过：行里的 `request`、汇总里的四个键、`summary.md` 的那一句；`request` 形状不对时报错 |
| `test_resolve_mode_and_cli` | 旧口径 temperature 只许 0；dist 模型评测 timeout 只许 600；基线策略不检查；CLI 各种非法组合都以 SystemExit 结束且没有调用 `run` |
| `test_openai_request_body_k1_unchanged_and_dist_carries_sampling` | 旧口径行没有 `request`；dist 行 `attempts == 1` |
| `test_dist_row_fields_and_invariants`、`test_baseline_policies_change_seed_by_index` | 基线策略的 `request` 为 None |

变异检查（最终代码）：73 处不同的变异，脚本逐条确认替换模式存在（找不到即报错，不会把"没改成"算作"没发现"），73 处全部被发现。
其中 15 处针对第二轮的新代码（温度与超时的检查、CLI、meta、`request`、重发统计）。

真实判分加 spawn 进程池的 dist 试跑在第二轮改动后重做了一遍，结果与第一轮相同（基线策略，`request` 为 None，汇总里 `request_tasks == 0`）。

### 12.4 新的文件 sha256（17:05）

| 文件 | sha256 |
|---|---|
| `rl/v6/eval.py` | 436e012fa5b7fe50cfc29c13888c934ce0331f77cb17b621108fb01707eeca64 |
| `rl/v6/dist.py` | a72efc679b910521a6e44630ac77484c6d4c3a6af0d341175b36d9b832d77eff |
| `rl/v6/diag.py` | a5a8f2ef09e142a4023cf90f4453eca775cc2ac5607c0bc9dec227d497af18b4（未变） |
| `rl/harness/client.py` | cee63f2d3699a31e699cfbe5c0e3bf79897d95444f26904f18e43f3b1632acfc |
| `rl/tests/test_v6_2_eval.py` | 8948fb28ade6fbf4b6c8e60cdb5f28ab8555f5922c4bbe9191bd0976e0e77832 |

### 12.5 第二轮里我自行决定的细节

1. `summarize_dist` 比要求多给了 `request_tasks` 与 `request_elapsed_s_max`。前者是分母：`resampled_tasks == 0` 既可能是"没有重发"，也可能是"没有记录"，要靠它区分。后者用来看最长的请求离 600 秒有多远。
2. 请求记录靠 `Answers`（list 子类）从 `respond_many` 带回 `evaluate_one`。没有给 `respond_many` 加第五个参数，因为现有替身是四参数的。
3. 替身客户端不写 `meta` 时，行里的 `request` 记 None，不报错。真实客户端成功时一定会写。
4. 旧口径的 temperature 必须给出；布尔值不算数；0 与 0.0 原样留在 manifest 里（同样的输入得到与 v6.1 相同的清单）。
5. dist 的 timeout 只对 `policy == 'openai'` 检查，值原样留在 manifest 里（600 或 600.0）。
6. CLI 对"dist 模型评测没配 `--timeout 600`"也用 `p.error` 提前报错。指示只要求 `resolve_mode` 检查；CLI 的缺省值按要求没改。

### 12.6 仍然存在的局限

1. **整轮退出后续跑造成的重采记不到。** 某题重发用尽时评测报错退出，这一题不落盘；续跑时它重新请求，`attempts` 从 1 数起。
   所以 `resampled_tasks` 只数"一次调用内重发过"的题，不含"上一轮失败、续跑重来"的题。后者只能从流水线日志里看评测进程退出过几次。
2. **行里没有策略名**，`summarize_dist` 不能要求模型评测的每一行都带 `request`。建议 `collect.verify_eval` 在 `options.policy == 'openai'` 且口径为 dist 时检查每行的 `request` 是 dict。
3. **重发过的题目前只是数出来**，没有从任何统计里剔除，也没有做敏感性分析。怎么用这个数（比如占比超过某条线时复核）是预注册层面的事，由决策智能体定。
4. §8 第 1 条仍然成立：没有对真实评测服务测过 `n=8` 加 `top_p`、`top_k` 的请求。
