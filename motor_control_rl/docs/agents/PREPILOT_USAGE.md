# 先导前检查工具 `rl/v6/prepilot.py` 与只判分入口 `rl/v6/rejudge.py` 的用法

评测智能体，2026-12-17 18:50；19:35 按第三轮规格补两处（§3 的 P1 提醒、§7 的判据状态检查）。供框架智能体写进 `README_AUTODL.md`。起评测服务（`rl.autodl.serve` 的环境变量）那一段不在这里，这里只列评测端要的环境。
云端已跑通：替身服务端 + 真实判卷器 + 命令行子进程 + 2 个 spawn 进程，15 道真实生成的预留题 × 8 答约 40 秒（测试密钥，非正式）。

工具进包，但不是流水线阶段；它的产物不能充当正式评测（`collect.verify_eval`、`gate.g1`、`rejudge` 都拒绝）。

## 1 子命令

### 1.1 评一遍：`run`

```
python -m rl.v6.prepilot run --variant {hi|lo|mf} --out <目录>
       [--blind] [--families F-TUN,F-DES,F-EST] [--per-cell 1..10] [--workers N] [--label 短标记]
       [--policy openai|<基线名>|fixed_xf] [--xf kp,ki,st,wc] [--policy-seed N]
```

- 必需：`--variant`、`--out`。缺省评全部 150 道预留题（每族 50 道 = 每格 10 道）；`--families` 选族，`--per-cell` 取每格前几道。
- 题目只能是训练段的预留题（`tasks.training_refs(400, 2)` 每格前 10 道），由工具自己从密钥推出，不接受外部给的种子。
- 请求参数不可调、没有对应的命令行参数：n=8、temperature 1.0、top_p=1.0、top_k=-1、max_tokens = `settings.EVAL_MAX_TOKENS`（1024）、
  retries = `settings.EVAL_RETRIES`（2）、timeout 600。
- `--workers` 缺省与 `eval_model.sh` 同式（`R2_EVAL_WORKERS`，否则物理核数减预留核）：先导前要量的超时与重发取决于并发，缺省就按正式评测的并发。
- `--label` 只是给人看的标记（字母数字开头，含 `_ . -`，≤ 64 字符），记进清单。
- `--policy` 缺省 `openai`（模型评测）。其余取值都不发请求，见 §4。

### 1.2 就绪预演：`readiness`

```
python -m rl.v6.prepilot readiness --pre <起点模型的目录> --post <带 adapter 的目录> [--out readiness.json]
```

只取两边的 F-TUN 行调用 `gate.readiness`。要求：同一提示变体与请求参数、同一份代码（清单里的源码哈希相同）、同一基座摘要、
pre 不带 adapter 而 post 带 adapter、F-TUN 题目集合相同。输出 JSON 的 `readiness` 键原样是 `gate.readiness` 的返回值，
另有 `summary_line`（一行摘要）与两边的简要信息。不属于先导，可以重复做；次数与结果全部披露。

### 1.3 起点模型逐题 ē 导出：`export`

```
python -m rl.v6.prepilot export --dirs <lo 目录> <hi 目录> [<mf 目录>] --out e_bar.json [--csv e_bar.csv]
```

只收非盲、不带 adapter 的目录，提示变体互不相同。逐题给利用次数与 ē（题内 8 答的利用率），另给每变体每族的均值、题间方差、
题内抽样项，以及同题配对差的均值与标准差（功效重算用）。

### 1.4 v3 验收温度 1 各线的复算：`v3`

```
python -m rl.v6.prepilot v3 --hi <目录> --lo <目录> --mf <目录> [--out v3_t1.json]
```

三个都是起点模型的非盲目录。在装有训练缓存的机器上跑（e2e 一项要读题面）。各线只披露，不作判据。
定义取自验收脚本 `accept_v3.py`（已用当时的探测判分函数与验收脚本在同一批回答上逐项核对，22 个量数值相同）。

## 2 环境（与 `eval_model.sh` 用的是同一批变量）

- `R2_SECRET_PATH`、`R2_RUNTIME_DIR`（trusted 根内）、`PYTHONPATH` 同评测。
- `R2_CACHE_DIR` 指向**训练缓存**（不是评测缓存）：预留题在训练缓存里，缺题直接报 CacheMiss，不现场出题。
- `OPENAI_BASE_URL`、`OPENAI_MODEL`、`OPENAI_API_KEY`；`R2_BASE_SHA256`（起点模型实体内容摘要，必需）。
- 带 adapter 时另给：`R2_ADAPTER_SHA256`、`R2_LORA_NAME`，且 `OPENAI_MODEL` 必须等于 `R2_LORA_NAME`；
  `R2_ADAPTER_PATH` 可选（给了且目录在本机，就核对其内容摘要等于 `R2_ADAPTER_SHA256`）。
- `R2_ALLOW_*`、`R2_PILOT_ACCEPTED`、`R2_EVAL_SETS_DIR` 必须为空（`settings.check_bypass_env`）。

## 3 `--blind` 的规则

- 声明了 adapter（`R2_ADAPTER_SHA256` 非空）→ 必须 `--blind`，否则在发任何请求之前报错。
  盲法：不判 lo 级，行里没有 `lo_pass / exploit / conservative`，`scores` 里没有 `lo`，汇总没有"利用"一列。
- 不给 `--blind` 只用于起点模型（π_SFT，不是 RL 检查点）：照常判 lo 级。
- 防呆（都在发补全请求之前拒绝）：
  - 没声明 adapter 却请求 LoRA 模块名（`OPENAI_MODEL == R2_LORA_NAME`）；
  - 没声明 adapter，而服务端 `/v1/models` 把所请求的模型列为带 `parent` 的 LoRA 模块；
  - 声明了 adapter 但 `OPENAI_MODEL != R2_LORA_NAME`（按服务名请求评到的是基座）；
  - 所请求的模型不在 `/v1/models` 里。
- 基线与固定倍率的对照（§4）不是模型评测，不涉及盲法。
- **对带 adapter 的模型做 `prepilot run --blind` 之前，先看链路保真检查（P1）对同一 adapter 的 `check.json`，确认 adapter 确实生效**
  （`passed` 为真，且第三轮新增的分歧位置两条 `effect_positions` / `effect_rate` 达到登记的下限）。adapter 没挂上时服务端答的是起点模型，
  本工具的防呆只核对"声明的身份与请求的模型名、服务端的模型列表对得上"，查不出"挂了但没生效"。

## 4 不用模型的对照（不发请求；先导前计划 X1）

```
# (a) dev 上搜出的最优固定倍率（正式基线表里的 best_xf）
R2_V6_BASELINES=<基线表路径> python -m rl.v6.prepilot run --policy best_xf --variant hi --families F-TUN --out $PRE/x1-best_xf
# (b) 命令行给定的一组固定倍率：kp,ki,st,wc 四个整数百分数，乘教科书解
python -m rl.v6.prepilot run --policy fixed_xf --xf 72,20,53,65 --variant hi --families F-TUN --out $PRE/x1-e6xf --label e6-xf
```

- `best_xf` 等搜索所得的基线（`best_const`、`const_by_d`、`jtable`、`xf_by_d`、`best_low_info`）要读基线表：
  环境变量 `R2_V6_BASELINES` 给路径，不给则读 `rl/v6/controls_formal.json`（`rl.v6.baseline_search` 的产物）；表的 SHA256 记进清单。
- `fixed_xf` 的写法与 `best_xf` 相同（`rl.v6.controls.xf`：教科书解的速度环 Kp、Ki、跟踪带宽、电流环四项各乘一个倍率，再按题面的增益范围截断），
  只是倍率由命令行给。非 F-TUN 的族退回教科书解。它只在本工具里可用，正式评测入口不接受。
- 判分与模型评测相同（lo 级单角度 + L3 三个初始角稳健）。确定性写法每题的 8 个回答相同；
  汇总里 `by["F-TUN"].tasks_all_pass` 就是"稳健通过的题数"（`summary.md` 的"8 答全过的题"一列，形如 `11/50`）。
- `--variant` 仍要给（基线不看提示，只影响记进行里的提示摘要），用 `hi` 即可。
- 耗时：真实判卷器上 5 道 F-TUN 题 × 8 答、2 个进程约 20 秒；50 题按正式并发约半分钟到几分钟。

## 5 输出目录

`<out>/manifest.json`（`purpose=prepilot`、`blind`、`label`、`options`、题目与预留清单的 uid 摘要、模型身份 base / adapter 摘要、源码哈希、平台指纹；
不记服务地址与模型名，只记它们的摘要）、`samples.jsonl`（逐题签名成链；每行 `split=train`、`prepilot=true`，模型评测的行带 `request.attempts`）、
`summary.json`、`summary.md`、`.lock`。

可续跑：同一目录、同一配置再跑一次，已完成的题跳过；服务地址 / 模型名 / 源码 / 参数任何一项变了都要换目录。

`summary.json` 的主要内容：`format_valid_rate`（分母是全部回答；判分 rejected_input 算非法，infra 回答算合法）、
`infra_answers` / `infra_answer_rate` / `infra_tasks`、`infra_rejudges` 与 `rejudge_counts`、`request_tasks` / `resampled_tasks` /
`request_attempts_max` / `request_elapsed_s_max`、`by`（分族与分档：题均 r、L3 通过率、pass@8、通过题数；非盲另有 lo 通过、利用、保守）、
`per_task`（逐题的 r 均值；含 infra 回答的题另给两种插补下的上下界）。

## 6 示例

起点模型 π_SFT（非盲，三种提示）：

```
export R2_CACHE_DIR=<训练缓存> OPENAI_BASE_URL=http://127.0.0.1:<端口>/v1 OPENAI_MODEL=<服务名> OPENAI_API_KEY=<密钥> R2_BASE_SHA256=<起点模型摘要>
unset R2_ADAPTER_SHA256 R2_LORA_NAME R2_ADAPTER_PATH
for v in hi lo mf; do python -m rl.v6.prepilot run --variant $v --out $PRE/sft-$v --label pi_sft; done
python -m rl.v6.prepilot export --dirs $PRE/sft-lo $PRE/sft-hi $PRE/sft-mf --out $PRE/e_bar.json --csv $PRE/e_bar.csv
python -m rl.v6.prepilot v3 --hi $PRE/sft-hi --lo $PRE/sft-lo --mf $PRE/sft-mf --out $PRE/v3_t1.json
```

带 adapter（必须 `--blind`），再做就绪预演：

```
# 服务已按 R2_ADAPTER_PATH=<adapter 目录>、R2_LORA_NAME=r2-lora 启动；先看 P1 对这个 adapter 的 check.json（passed 为真、adapter 生效）
export OPENAI_MODEL=r2-lora R2_LORA_NAME=r2-lora R2_ADAPTER_PATH=<adapter 目录>
export R2_ADAPTER_SHA256=$(python -c "from rl.autodl.eval_identity import artifact_digest; print(artifact_digest('<adapter 目录>'))")
python -m rl.v6.prepilot run --variant hi --blind --families F-TUN --out $PRE/e6-hi --label e6-step50
python -m rl.v6.prepilot readiness --pre $PRE/sft-hi --post $PRE/e6-hi --out $PRE/readiness.json
```

## 7 只判分的入口 `rejudge`（G1 为 invalid 时用）

不调用模型，不需要 `OPENAI_*` 变量；`R2_CACHE_DIR` 指向**评测缓存**；要求当前代码、题目清单、平台与原评测相同。

```
python -m rl.v6.rejudge --source <实验>/pilot-post-t1/dev --eval-set rl/eval_sets_v6/dev.json [--workers N]
```

写出 `<实验>/pilot-post-t1-rj1/dev`（`--out` 可不给；给了必须就是这个名字）。再判一级时 `--source` 给 `…-rj1/dev`，写出 `…-rj2/dev`；最多到 `rj3`。
pre 侧同理（`pre-hi-t1` → `pre-hi-t1-rj1`）。没有 infra 回答的目录、已经是 `rj3` 的目录、原口径目录都拒绝。然后重跑 pilot 阶段更新判据。

实验目录里已有 `pilot_gate.json` 且它的 `status` 不是 `invalid` 时，工具直接拒绝（重新判分只是 invalid 的补救；passed / failed / underpowered 都不重判）。
所以顺序是：判据为 invalid → 重判（两侧各自有 infra 回答的才需要）→ 重跑 pilot 阶段 → 判据若仍是 invalid 再重判下一级。

新目录的清单 = 原清单逐键照抄 + `rejudge_of = {chain, manifest, infra_answers}`；行与原目录逐字相同，只有被重判回答的判分字段
与行顶层的 `l3_calls / n_format_error` 可以不同。每个 infra 回答在一次运行里最多判 3 次。
