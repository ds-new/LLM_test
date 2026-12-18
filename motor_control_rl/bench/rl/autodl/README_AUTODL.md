# R2-M3 AutoDL 训练包（第一部分）

> **v6 训练包（任务集 r2m1-v6、阶梯 v2 低保真级 L1h）**：设 `R2_TASKSET=v6`，见本文末"v6 训练包"一节；不设时以下 v5 流程逐字不变。
> **v6.2（2026-12-17 修订）**：`R2_TASKSET=v6` 下评测服务链（运行时 LoRA，不再合并）、评测口径（另加分布口径）、链路保真检查、先导门
> （G1，没有人工放行）都有改动，见文末"v6.2 修订"一节；"v6 训练包"一节里与之不同的说法以"v6.2 修订"为准。v5 流程不受影响。

**需在 AutoDL 上 setup.sh 实测确认。** 打包机没有 torch、verl、vLLM 或训练 GPU；本轮没有训练、模型下载、GPU 指标实测。配置键与接口按 verl 0.6.1 / vLLM 0.11.0 源码核对（证据见 CHANGELOG_PHASE1_verl.md），GPU 端行为须冒烟验收。

默认目标机（硬件运行时由 `rl/autodl/hardware.py` 探测，可用环境变量覆盖）：**4×A800-80GB PCIe**（GPU0/1 NUMA0、GPU2/3 NUMA1、无 NVLink）；56 物理核/112 线程；480GB 内存；系统盘30GB；数据盘 **/root/autodl-tmp 50GB**；base conda Python 3.12 / torch 2.8.0+cu128 / CUDA 12.8 / Ubuntu 22.04。

训练栈：**verl 0.6.1 + vLLM 0.11.0 + torch 2.8.0**（D1）。base conda 已有 torch、verl 0.6.1、transformers 4.57.1、flash_attn 2.8.1、peft、ray，缺 vLLM；setup.sh 建一个 `--system-site-packages` venv 叠加层，只装 `vllm==0.11.0` 及其缺的依赖，base 关键包用 pins 约束不重装（见下）。安装后 `pip freeze` 写入 `$R2_ENV_RECORD_DIR/constraints.txt`（默认 /root/autodl-tmp/r2-env），随结果回传；不转储环境变量。

## 接口证据与启动门禁

配置键按 verl v0.6.1（tag d62da49）`verl/trainer/config/ppo_trainer.yaml` 及子配置核对：launch.py 的 55 个覆盖键在 v0.6.1 Hydra 组合中全部存在（打包机用 hydra-core 1.3.2 + 同目录配置实测 `--cfg job --resolve`）。门禁分三层：
1. setup：`config_check --probe-keys` 判"键存在"（`rollout.name` 默认 `???` 也算存在，V5）；`--probe-step-patch` 用真实 DataProto 走 pop→repeat→union，确认奖励批带 global_steps。
2. `run_condition.sh --check`：数据清单 token_max ≤ max_prompt_length；`main_ppo <全部覆盖> --cfg job --resolve` 严格解析并解析插值；逐键核对解析值 = 覆盖值并检查不变量（vllm/safetensors/layered_summon、rmpad、动态批、无 KL、data.seed、balance_batch=false）；再在 CPU 上执行 verl 自己的 `validate_config` 与 Rollout/Model dataclass 实例化，并按 verl 的方式加载 r2_batch。
3. 冒烟（`run_all.sh smoke`）：GPU 上的 LoRA 同步、kill→续跑、组内多样性、显存与吞吐、merge→serve→eval 链路
   （v6.2：不合并，是"运行时挂 LoRA 的 serve→eval"链路）。

`verl_adapter.py` 注册 r2_batch，覆盖 verify，把 DataProto uid、global_steps、组内序号与 finish_reason 传入 extra_infos，再复用 batch manager。verl 0.6.1 只把步数写进生成批，奖励批拿不到（审查 V2）；adapter 加载时（TaskRunner 内、trainer 构造前）给 `RayPPOTrainer._get_gen_batch` 打补丁，把 trainer 的真实 `self.global_steps` 写进输入批 meta_info，训练与验证都经过它；只对 verl 0.6.1 生效，其他版本拒绝启动。EOS 集合与 finish_reason 的唯一实现是 `reward_fn.generation_eos_ids / finish_reason`（generation_config.json 全部 eos_token_id ∪ tokenizer.eos_token_id；Qwen3 为 151645、151643；缺 generation_config 即报错，不静默回退），适配层只调用（裁决 R8）。判分首次异常即置毒并抛出（置毒状态 reward_fn 与适配层共用），verl 的自动重调直接失败、不重复判分。另给 `_save_checkpoint` 打检查点轮换补丁（D6，见磁盘预算）。top-k 不假定连续八行是一组；每组必须完整 n=8。缺 uid、训练步数或组不完整直接报错，无静默降级。未看到 EOS 的回答保守按 length 判零。验证数据 extra_info.split=dev（须与 verl 的 validate 标志一致），所有条件一律 L3。

## 安装和数据

所有命令从 bench/ 执行，仅在 AutoDL 安装/下载。先由运维注入 R2_SECRET_PATH（已有32字节可信密钥文件的位置）、R2_CACHE_DIR、R2_RUNTIME_DIR（默认 `<trusted 根>/runtime`，必须在 trusted 根内，否则 L3 全部 infra_failure，configure 直接拒绝）、OPENAI_BASE_URL、OPENAI_MODEL、OPENAI_API_KEY、R2_SERVE_HOST、R2_SERVE_PORT。脚本不创建密钥、不保存地址或凭据；沿用冻结的文件密钥接口，密钥文件由外部管理，不能随包发送。

```bash
bash rl/autodl/setup.sh                     # 缺 clang 时报错；显式安装：R2_INSTALL_CLANG=1 bash rl/autodl/setup.sh
source /root/r2-venv/bin/activate
export PYTHONPATH="$PWD:$PWD/env" PYTHONDONTWRITEBYTECODE=1
export R2_REQUIRE_SECRET=1
export MODEL_PATH=/root/autodl-tmp/models/Qwen3-4B-Instruct-2507
python -c 'from modelscope import snapshot_download; import os; snapshot_download("Qwen/Qwen3-4B-Instruct-2507", local_dir=os.environ["MODEL_PATH"])'
bash rl/autodl/setup.sh --cpu-check
export R2_DATA_DIR=/root/autodl-tmp/r2-data
python -m rl.autodl.gen_data --out "$R2_DATA_DIR" --tokenizer "$MODEL_PATH"   # 进程数按物理核探测，R2_GEN_WORKERS 可覆盖
```

安装方案（D2，推荐 B，setup.sh 实现）：
| 方案 | 做法 | 新增磁盘（估计，未实测） | 取舍 |
|---|---|---:|---|
| A | vllm 直接装进 base conda | 约 2.5–3.5 GB（系统盘） | 最省事，但会改 base：vLLM 锁 outlines_core==0.2.11，与 base 里 sglang 0.5.5 的 outlines 0.1.11（要 0.1.26）冲突，另可能改 compressed-tensors/numba；无干净回滚 |
| **B（推荐）** | `/root/r2-venv`（系统盘）`--system-site-packages` 叠加层，base 关键包 pins 约束 | 约 2.5–3.5 GB（vllm、xformers、cupy、numba 等；venv 建完打印 `du -sh`） | base 不变，回滚 = 删目录；复用 base torch/flash_attn/verl 免下载 6+GB；风险是叠加层遮蔽 base 同名包（outlines_core 等，只影响不用的 sglang），pip check 会列出 base 自带冲突（setup 只对运行时包失败即停） |
| C | 独立 venv 全量重装 torch/vLLM/verl/flash-attn | 约 10–13 GB，下载约 4 GB | 最干净可复现，但 flash-attn 预编译 wheel 需 GitHub（network_turbo）否则源码编译数小时；系统盘 25GB 吃紧 |
| D | `conda create --clone base` 后加 vllm | 约 15–20 GB | 不必要 |

venv 放系统盘：数据盘要留给模型（约 8 GB）与每份约 18 GB 的恢复检查点。`R2_VENV`、`R2_BASE_PYTHON`、`R2_ENV_RECORD_DIR` 可覆盖。setup 依次：clang → 核对 base（Python 3.12、torch 2.8.0+cu128、verl 0.6.1、numpy<2、transformers **=4.57.1**（裁决 R7：沿用 base，不降级）、flash_attn）→ 磁盘 → venv + `pip install -c base-pins.txt -r requirements.txt` → pip check → 版本/接口探测（torch 与 transformers 必须来自 base、transformers 满足已安装 vllm 0.11.0 元数据声明的范围（冲突即停）、numpy 兼容模块生效、`vllm._C`、verl 的 vLLM LoRA 接口）→ 配置键存在性与 global_steps 行为探测 → 写 constraints。

冻结 C 仿真需要 clang（env/fidelity/native.py:72）。setup 默认不装系统包：缺 clang 时停止并给出命令；`R2_INSTALL_CLANG=1` 时以 root 执行 `apt-get install -y --no-install-recommends clang`；`R2_SKIP_CLANG_CHECK=1` 只装 Python 依赖（之后 CPU 检查会失败）。CPU 自检每族只一题，各级判分；L0 不是冻结生成校验器的合法评分等级，预期 rejected_input，实际训练只用 L1/L3。目标机 numpy<2 没有 `np.trapezoid`（冻结的 baselines.classical、metrics time_weighted 用到）：唯一的兼容实现在 `rl/harness/numpy_compat.py`（缺失时补 `np.trapz` 别名，不改冻结文件），由 launch、判分 worker、harness eval、gen_data、cpu_check 与 `runtime.configure` 在最早处导入（裁决 R6）。

训练6000题，三族×五档各400；密钥驱动 sample_seeds(train) 分散抽样。dev 从正式清单每格取两题，共30题；自动检查全部 dev/test/ood 种子与训练不交叉、指纹一致。ground_truth 仅族/档/种子/命名空间/指纹；prompt 严格来自 render_prompt(public)。可信 parquet、引用、EST完整缓存都不能放进策略附件。

EST 调用冻结 generate，使用 R2_CACHE_DIR 缓存；生成进程数默认 = 物理核−2，manifest 记录生成墙钟总和（不是端到端时间）、所用 max_prompt_length 与 tokenizer 的 p99/max，实际仿真 CPU/L3 记录在 R2_RUNTIME_DIR/est_generation_cost.jsonl。max_prompt_length 默认 **3584**（D4；审查实测 EST 最长约 3276 token、最坏上界 3318），gen_data 与 launch 同源（MAX_PROMPT_LENGTH 或 defaults.json）；超过就失败，不过滤长题、不截断波形；launch 启动前再核对清单 token_max。

## 训练与评测

所有阶段经 `rl/autodl/run_all.sh <阶段>` → `python -m rl.autodl.pipeline <阶段>`（D11，幂等可续跑；输出同时追加到 `$R2_EXPERIMENT_DIR/pipeline-<阶段>.log`，训练日志追加到 `<运行目录>/train.log`）：

```bash
export R2_EXPERIMENT_DIR=/root/autodl-tmp/r2-runs SEED=42
bash rl/autodl/run_all.sh check    # resolve + CPU 实例化 + 判分预检（不训练、不关机）
bash rl/autodl/run_all.sh smoke    # 4 步冒烟
bash rl/autodl/run_all.sh pilot    # pre(dev) → 先导 50 步 → pilot-post(dev) → 判据
bash rl/autodl/run_all.sh main     # 判据通过后：pre(test/ood) → 四条件各 150 步 + post(dev/test/ood) → 预算审计
R2_EXTRA_SEEDS=43,44 bash rl/autodl/run_all.sh seeds   # D13：C-hi/C-lo 追加种子（训练 + post 评测）
bash rl/autodl/run_all.sh all      # pilot，判据通过则自动 main
```

- **smoke**（R2_SMOKE=1、TOTAL_STEPS=4、SAVE_FREQ=TEST_FREQ=2、学习率 `R2_SMOKE_LR`，默认 3e-4，只在冒烟生效）：落盘 rollout；第 3 步封印后 kill 整个进程组（再按 R2_RUN_DIR 只清理本运行遗留的判分/Ray 进程；**不执行 ray stop**），从第 2 步检查点续跑到结束；检查账本出现续跑边界、有效步数/rollout 正确、确有重放；每步 `training/rollout_probs_diff_mean/max`、`rollout_actor_probs_pearson_corr` 存在且第 2 步起不超过 max(3×第 1 步, 0.05)（启发式阈值；大学习率下同步失败会让偏差随步数增大）；**LoRA 同步正对照**（F3）：第 4 步验证的 30 题贪心输出 vs.“合并 final_adapter 后 serve”与“基座 serve”在同 30 题上的贪心输出，逐题比较公共前缀，精确单侧符号检验 p<0.01 才通过；合并与基座输出全同（正对照不成立）或 verl 输出更接近基座都判失败（`smoke.sync_agreement`，输出在 `smoke-sync/`；v6.2 下“合并 final_adapter 后 serve”换成“运行时挂 final_adapter 的 serve”，文件名与结果键名不变）；**组内多样性**（裁决 R5：同一 prompt 的 8 个回答完全相同的组占比 ≤5%）；导出 → prune → merge → vLLM 服务 → eval dev 每格 1 题（15 题；v6.2 没有 merge 这一步）。报告 `smoke/smoke_report.json`（五项）。冒烟未通过时保留 checkpoints/ 与 adapters/，修好后原样重跑。冒烟时 `VERL_LOGGING_LEVEL=INFO`（vLLM 加载 LoRA 的日志可见）。
- **先导判据**（D11）：dev 300 题同题配对，Δ = p_post − p_pre ≥ 10pp（整数比较）且精确 McNemar 双侧 p<0.01（`rl/autodl/gate.py`，结果 `pilot_gate.json`，同时报告格式错误率变化与按族 Δ）。**test 只在最终评测用一次**：pre 与 pilot-post 只评 dev；基座的 test/ood 与各条件 post 在 main 阶段评。
- **过程日志**（D12）：全程落盘 rollout（`<运行目录>/rollouts/<step>.jsonl`）与验证生成（`validation/`）；verl file logger 指标（`metrics/metrics-<UTC>.jsonl`，每次启动新文件）；验证每 25 步 L1+L3；adapter 每 50 步快照到 `adapters/step_N`。**正式运行也打开 `calculate_log_probs`**（F3；`algorithm.rollout_correction` 全关，只做监测、不改损失），训练结束写 `metrics/sync_audit.jsonl`（逐步 rollout_probs_diff），随 collect 回传。每次启动/从头重训/final_seal 记入 `<运行目录>/launches.jsonl`（含 GPU/Ray 独占检查结果）。
- **长任务必须在 tmux 或 nohup 下运行**（F14）：`run_all.sh` 在前台终端（无 tmux/screen）直接运行除 check 外的阶段会被拒绝（退出码 3），`R2_ALLOW_FOREGROUND=1` 可强制。写法见 AUTODL_CHECKLIST.md。
- **GPU/Ray 独占**（F7）：启动 verl 与 vLLM 服务前检查本机是否有不属于本次运行的 Ray 进程或显存占用（>`R2_GPU_IDLE_MB`，默认 2048 MiB），有则等待至多 `R2_GPU_GUARD_WAIT_S`（默认 120 s）后拒绝启动并列出进程——脚本从不结束别人的进程。verl 以 `RAY_ADDRESS=local`、`RAY_TMPDIR=${R2_RAY_TMPDIR:-/tmp/r2-ray}` 启动，总是新起本地集群，TaskRunner 继承本次 `R2_*`（依据见 rl/autodl/gpu_guard.py 文档串）。
- **自动关机**（D14）：每个阶段（smoke/pilot/main/seeds/all/collect，**collect 也会关机**）结束——成功、失败或先导未通过——先 collect，再最多等 10 分钟执行关机。存在 `/root/autodl-tmp/HOLD_SHUTDOWN` 则不关机并继续等待，删除后重新进入 10 分钟倒计时；`R2_NO_SHUTDOWN=1` 干跑（只记录将执行的命令）；终端 Ctrl-C 只 collect 不关机。关机命令依次尝试 `/usr/bin/shutdown`（AutoDL 帮助文档「省钱小妙招·执行完成后自动关机」推荐的完整路径，https://www.autodl.com/docs/save_money/）、`shutdown -h now`、`/sbin/shutdown -h now`、`poweroff`、`halt -p`，每条的返回码写入 `$R2_EXPERIMENT_DIR/shutdown.log`；每条命令执行前都重新检查 HOLD 文件（F14）。`R2_SHUTDOWN_GRACE_S`（0–600）可缩短等待。

默认32题×8回答、max_prompt 3584 / max_response 1024（评测 max-tokens 同为 1024）、LoRA rank64/alpha128/all-linear、lr=1e-5、**无 KL**（use_kl_loss=false、use_kl_in_reward=false，所有条件一致；LoRA 下因此不创建 ref 角色）、clip低0.2/高0.28。效率（D5）：use_remove_padding=true、use_dynamic_bsz=true、ppo_max_token_len_per_gpu=16384、log_prob_max_token_len_per_gpu=24576；同步判分（异步判分留给后续工作包）。rollout：vLLM、`load_format=safetensors`、`layered_summon=true`、TP=1，每卡一个引擎做数据并行。每25步dev30题验证（test_freq），每50步保存（save_freq）。若安装版未输出 adapter_config.json/adapter_model.safetensors，停止，不能冒充导出成功。Hydra 输出写到 `$R2_RUN_DIR/hydra`。

硬件：GPU 数由 nvidia-smi 探测（尊重 CUDA_VISIBLE_DEVICES），`GPUS` 覆盖；必须整除每步 256 条回答（1/2/4/8）。判分进程数默认 = 可用物理核 − 2×GPU − 4（目标机 44），`R2_REWARD_WORKERS` 覆盖；评测判分进程默认 = 可用物理核 − 4（评测时无训练进程，目标机 52，`R2_EVAL_WORKERS` 覆盖）；数据生成默认 = 可用物理核 − 2（`R2_GEN_WORKERS`）。单卡或显存<75000MiB默认 offload=true、GMU=.45；否则 offload=false、GMU=.55，可用 OFFLOAD/GMU 覆盖（未验证无OOM）。研究设计参数不随卡数改变。FULL_FINETUNE=1 切全参 lr=1e-6，强制检查数据盘≥150GB（pipeline 不支持全参）。SEED、TRAIN_BATCH_SIZE、R2_N、MAX_PROMPT_LENGTH、MAX_RESPONSE_LENGTH、LR、TOTAL_STEPS、SAVE_FREQ、TEST_FREQ、PILOT_STEPS、MAIN_STEPS 可覆盖。

**种子局限（裁决 R5，同时写入每个运行的 run_config.json `seed_semantics`）**：SEED 只进入 verl `data.seed`（训练数据顺序）；verl 0.6.1 的 vLLM 采样种子写死为 0（`vllm_rollout_spmd.py:249`）、LoRA 初始化也不随 SEED，因此种子复制实验的随机性只来自数据顺序。默认 1 个种子；多种子实验前由人类决定是否打补丁。

续跑沿用 trainer.resume_mode=auto；run_config.json 记录全部覆盖值、基座摘要与**奖励代码哈希**（`reward_fn.reward_sources()`：rl/harness/*.py、rl/autodl/reward/*.py），任何一项变化都拒绝在同一运行目录续跑（唯一例外：`R2_KEEP_CKPTS` 只影响磁盘，可在续跑间切换）。
**任何单次崩溃后原样重跑同一条命令即可**（F1/F2）：launch 先按 `rl/autodl/run_state.py` 判定运行目录状态——续跑、从头重训（上一次的 adapters/rollouts/validation/metrics 与未被指向的检查点改名为 `*.stale-<UTC>` 留档、FSDP 分片删除，账本由 abort/resume 会话边界如实记录）、或检查点已达 TOTAL_STEPS 时**只做后处理绝不再启动 verl**（verl 0.6.1 的 fit 没有“已达总步数”保护，再启动会多训一步）；状态表见 CHANGELOG_PHASE1_fix.md。判分账本可能包含回退检查点后重复 rollout 的真实开销（审计按身份去重、单列重放成本）。

## 奖励与预算

C-hi=L3；C-lo=L1；C-mf-topk=全部 TUN/DES 回答先 L1，每组在**合法回答**中按 (−L1 奖励, 哈希) 取前 2 个改判 L3；C-mf-rand=全部先 L1，每组在合法回答中按加盐哈希**恰好取 2 个**（不足 2 个则全选）改判 L3。合法 = parse-v3 解析 ok 且 L1 不是 rejected_input。**F-EST 在所有条件下只按主判据（对真值）判分、零仿真，也不进入 L3 选择**（D8）。**C-proxy 本轮取消**：一致性代理只比较 id/iq/speed 闭环量，对 Rs/Lq 结构性失明（physics_tasks P5）；launch、run_condition.sh、奖励层与账本都拒绝。奖励只取 0/1，格式塑形关闭；非法、截断（finish_reason=length）、多代码块判零。

验证（dev 30 题，每 25 步）：一律 C-hi 口径，奖励取 L3；**非 EST 题同时记录 L1 与 L3**（D12，RQ1 过程曲线；`python -m rl.autodl.audit_budget --validation-curve <rewards.jsonl>`）。

判分进程数默认 = 可用物理核 − 2×GPU − 4（目标机 44，`R2_REWARD_WORKERS` 覆盖）。infra_failure（包括嵌套 evaluations）重试一次；熔断（F9）：本批某判分级最终 infra 比例 > `R2_MAX_INFRA_FRACTION`（默认 2%）**且**个数 ≥ `R2_MIN_INFRA_FAILURES`（默认 3），或同一判分级最近 `R2_INFRA_WINDOW` 批（默认 10，训练/验证分开，进程内）累计满足同样两条，或启动预检失败即停止；未达熔断的失败样本照实入账（infra_failure=true、奖励 0）并在日志告警，不静默；launch 在拉起 verl 前另跑一次独立预检。首次异常即置毒：reward_fn 与 verl_adapter 共用同一置毒状态，verl 的自动重调直接失败、不重复判分。每次尝试都写 step/uid（可信任务引用哈希）/group(verl uuid，仅诊断)/sample_index/family/condition/level/passed/status/实际 l3_calls/cost_cpu_s；训练与验证费用分开。

日志 scheduled_l3_fraction 是调度比例（topk/rand 为 2/8），**不等于实际调用比例**：实际比例 = min(2,V)/V（V 为组内合法回答数），训练早期格式错误多时会超过 25%（裁决 R1：按 D8 实现，审计逐步、按族输出实际比例，是否改配额由人类决定）。audit_budget 输出 `actual_l3_ratio`、含重放的比例、`actual_l3_ratio_by_family` 与 `actual_l3_ratio_by_step_family`；pipeline 写 budget-*.json。

## 耗时估算（全部是假设，非训练结果）

> 下表是第一版假设（3072/2048 长度、TP=2、未去填充、含 KL），已被 D4/D5 配置取代，仅留作记录；新估算见 reviews/independent_20261107/efficiency.md §3.3，以冒烟实测为准。

成本引用 analysis/R2_baselines.md 的 test 情景：原512回答/步 CPU171.535–212.183秒；此处256回答折半85.7675–106.0915秒。假设 Xeon 单核比 M5 慢1.5–3倍、22核理想并行，则判分约5.85–14.47墙钟秒/步；多保真须另加L1，不能直接乘.25。

|阶段|公式与假设|估算|
|---|---|---|
|rollout/步|32×8×2048=524288 tokens；双卡合计1000–3000 token/s|175–524秒|
|训练/步|保守6×4e9×256×(3072+2048)=3.146e16 FLOPs；有效60–150 TFLOP/s|210–524秒|
|C-hi150步|上述rollout+训练+判分，串行相加|约16.3–44.3小时|
|先导50步|同假设线性缩放|约5.4–14.8小时|
|四条件+先导|650步，不含评测/生成/安装|约70–192小时|
|数据生成/评测|EST首次生成、token长度、服务吞吐待实测|未验证|

FLOPs为全参式保守估算，LoRA反传、实际输出长度、prefill、通信、参考模型和KV缓存会改变耗时；不能据此承诺租机时长。先导应采集实际吞吐再更新预算。

## 磁盘预算（D6；估算上界，冒烟时用 du 校准）

由 `python -m rl.autodl.disk --table` 生成（数值只在 rl/autodl/disk.py 维护）：

|内容|位置|估计 GB|处理|
|---|---|---:|---|
|Qwen3-4B-Instruct-2507 基座（bf16 safetensors + tokenizer）|数据盘|8.1|常驻|
|训练/验证 parquet + 清单|数据盘|0.1|常驻|
|EST 题面缓存 R2_CACHE_DIR|数据盘|0.1|常驻，禁止删除|
|环境记录 r2-env（pins/freeze/pip check）|数据盘|0.05|常驻，随结果回传|
|L3 编译缓存 $R2_RUNTIME_DIR/cache|数据盘|4.0|约 72 KB/次 L3，C-hi 150 步约 3.7 GB；每个阶段结束后删除|
|可恢复检查点（fp32 基座分片 + LoRA + Adam + adapter）|数据盘|18.2|每份的大小；同时至多 R2_KEEP_CKPTS 份——v5 缺省 1 份，v6.2 的正式训练固定 2 份（36.4 GB：先写新、核验、再删旧）；条件结束核验后 prune|
|adapter 快照 adapters/step_N（每 50 步，0.53 GB/个）|数据盘|1.6|每个 150 步条件 3 个（50/100/150）；final_adapter 硬链接不重复占盘|
|rollout/验证落盘 + 指标 + 账本 + 日志（每个运行）|数据盘|0.4|常驻，随结果回传|
|评测输出（每阶段 1200 题）|数据盘|0.05|常驻|
|分布口径评测输出 <名>-t1 与链路检查 chain-check/（只有 v6.2：每题 8 个回答，含原始回答）|数据盘|0.6|全部评测合计的估算（未实测）；常驻，随结果回传（chain-check 的 served.jsonl 不回传）|
|合并评测临时模型 r2-eval-*（只有 v5；v6.2 运行时挂 LoRA，不生成）|数据盘|8.1|只在 v5 评测期间存在（先 prune 再合并）|
|数据盘安全余量（watchdog 低于即停）|数据盘|8.0|—|
|venv 叠加层 /root/r2-venv（vllm/xformers/cupy/numba 等）|系统盘|3.5|常驻；--no-cache-dir|
|Ray /tmp/ray 会话日志 + triton/vLLM/torch 编译缓存 ~/.cache|系统盘|3.0|条件之间可删旧 Ray 会话|
|系统盘安全余量（watchdog 低于即停）|系统盘|3.0|—|

峰值（不含余量）：第 4 个条件训练中约 **39.6 GB**（常驻 8.9 + 先导与前 3 个条件留下的 adapter/日志 6.5 + 检查点 18.2 + 编译缓存 4 + 本运行 adapter/日志 2.0），加 8 GB 余量 47.6 GB，**清理后 48 GB 可用时勉强够**；评测期约 23.6 GB（v5：含 8.1 GB 的合并临时模型；v6.2 不合并，评测期约 16.1 GB，`peak_gb.eval_runtime_lora`）。若 `df` 显示可用 <48 GB，先删除已完成运行的中间 adapter（adapters/step_50、step_100，已随 collect 回传后）或扩容。adapter 若实际为 bf16（0.26 GB/个）则宽松一倍。
**v6.2 不要删中间 adapter**：main 结束前的 N1（`rl/v6/stages.n1_outputs`）要用 C-hi、C-lo 两个条件的 `adapters/step_50` 与 `step_100` 在 test 上做分布口径评测，缺了会报"缺中间检查点"；v6 的数据盘按 100 GB 准备，不需要靠删它们腾空间。

做法（D6）：
- **检查点保留份数 `R2_KEEP_CKPTS`**（F1，重新评估裁决 R10）：verl 的 `max_actor_ckpt_to_keep` 只在同一进程内轮换，续跑后会让新旧两份 18 GB 检查点并存；verl_adapter 给 `RayPPOTrainer._save_checkpoint` 打补丁（保存前 `prune.rotate_before_save`、保存后 `prune.rotate_after_save`）。adapter 快照只取 `latest_checkpointed_iteration.txt` 指向的目录（verl 最后写它，被指向即写完）。
  - `1`（默认，50 GB 数据盘只能用它）：保存前快照并删除旧检查点，再写新的（与 verl 自身“先删后写”相同）。**崩溃窗口的真实代价**：窗口 = 删除旧检查点之后、verl 写完新检查点并更新 tracker 之前（rmtree 数秒 + 写约 18 GB 分片；按 0.3–1 GB/s 约 20–60 s，加 FSDP 汇总，估约 1 分钟，未实测）。窗口内崩溃 → tracker 指向已删目录 → verl 从第 1 步重训：**损失该条件此前全部训练步**（第 100 步保存时崩溃损失 100 步，第 150 步保存时损失全部 150 步，约等于一个条件的完整 GPU 时间；按冒烟实测 `timing_s/step` 换算）。修复前还会因 adapter 快照冲突而永远续跑失败（复核 F1）；修复后原样重跑自动留档旧产物并从头训练，账本如实记录两段会话与重放成本。每个 150 步条件有 3 次保存，窗口占总训练时间约 3 分钟/数十小时，概率很小但代价最大。
  - `2`（扩盘后推荐）：保存前只删未被指向的残留，保存后核验（tracker 已指向新目录、model 分片与 data.pt 在）再删旧检查点——先写新、核验、再删旧，任何时刻崩溃都至少有一份完整检查点，最多损失 save_freq 步。需要数据盘多 18.2 GB：train 阶段预算 50.4 GB、峰值 57.8 GB（`python -m rl.autodl.disk --table`），**由 `disk.check` 决定是否允许**，不足即拒绝启动并提示（不静默降级）；数据盘扩到 100 GB（裁决 R9 的建议）即满足。切换不影响续跑配置一致性。
  另外 `disk.check` 拒绝在实验目录下仍有其他未 prune 运行时开始新训练。
- **中间 adapter 每 50 步**：save_freq=50，每次保存后快照（只存 adapter）。
- **prune**：条件结束后 `prune.prune_run` 先核验账本 final_seal 完整验链、final_adapter 与 sha256.json 及最终检查点 adapter 一致，再删除 `model_/optim_/extra_state_*.pt` 分片与 data.pt，写 pruned.json。手动：`python -m rl.autodl.prune --run-dir <运行目录> [--runtime-cache "$R2_RUNTIME_DIR"]`。
- **启动前检查**：每个训练/评测阶段前 `disk.check`（train 需数据盘空余 32.2 GB、合并评测 16.2 GB、系统盘 5 GB；v6.2 的评测不合并，带不带 adapter 都按 8.1 GB 的 `eval_base` 口径），不足即停；训练中 launch 与 pipeline 每 5 秒检查数据盘 ≥8 GB、系统盘 ≥3 GB。

## 已知局限（研究设计，需人类知情；复核 F12，代码未改）

1. **C-mf-topk 近似“L1 通过者中随机抽查”**：L1 是 0/1 二值，“按 L1 取前 2”在组内实际是在 L1 通过者中按哈希随机取 2 个；被选中的两个用 L3 重判（可能被降为 0），其余 L1 通过者保留 1 分——被抽中的反而可能吃亏，L3 信号被稀释。与裁决 R1（实际 L3 比例 = min(2,V)/V）同属多保真配额设计问题，应写进预注册。
2. **C-lo 的含义因提示 v3 而改变**：提示 v3/v3.1 对所有条件都写“最终按 L3 验收”并列出 L3 控制器细节，C-lo 因此是“提示描述 L3、奖励按 L1”的错配条件。条件之间没有混杂（提示相同），但 C-lo 不再是“纯 L1 世界”，应写进预注册。
3. **先导判据 Δ 可能主要来自格式学习**：pilot_gate 已报告格式错误率变化，但判据本身没有扣除格式因素；建议预注册增加“只看两次都格式合法的同题”的配对 McNemar 作为并列报告（本轮未实现，等人类决定）。
4. 训练中的验证集（30 题）是 dev（300 题）的子集；训练过程中没有据此做任何选择（无早停/选检查点），不构成泄漏，写明即可。

## 已验证与遗留

本机（无 torch/verl/vLLM/GPU）：rl 全部非 slow 测试与 slow 测试通过（数字见 CHANGELOG_PHASE1_fix.md）；端到端假批次（32 prompt × n=8，四条件 × 三族，经 verl_adapter → reward_fn → 账本 → 审计）通过，其中一小部分走真实 L1/L3。没有执行安装、下载、GPU 训练或完整评测。

尚须目标机确认（逐项命令见 AUTODL_CHECKLIST.md）：依赖解析、LoRA→vLLM 权重同步（rollout_probs_diff）、元数据传递、适配器导出与 PEFT 合并、token p99、真实磁盘峰值与检查点大小、`/usr/bin/shutdown` 在 AutoDL 容器内的实际效果。服务与可信调度共机不构成 OS 文件隔离。

## 白名单打包、上传、回传与导入（R2-M3-02）

包分为 `trusted/`（以 bench 为根的可信源码、静态参数与评测集）和 `metadata/`（bundle_manifest.json）。没有策略附件区；策略仅接收 render_prompt 消息。`rl/eval_sets/` 是可信端文件，不可加入训练数据或模型可检索附件。同机部署不提供 OS 隔离保证，密钥可被同权限进程读取；不要启用模型工具调用或任意代码执行。

固定白名单不遍历 hidden、notes、参考解、对抗目录。vendor 包含编译必要源码/头文件、静态 configuration.json，以及冻结加载器必需的 identification/summary.json 与 tools/foc.py；不含运行缓存或二进制，不改冻结源码。`rl/tools/freeze.py` 为只读冻结校验入口。依赖沿用既有固定版本，无新增第三方依赖。

以下命令在本机 bench/ 执行。默认 --out 是 rl/releases/autodl.tar.gz；受角色写权限限制时使用 notes 下的新路径。输出文件和旁路 manifest 均拒绝覆盖。

```bash
python rl/tools/pack_autodl.py --dry-run
python rl/tools/pack_autodl.py --out notes/rl_engineer/r2m3/bundle_test/autodl.tar.gz
python rl/tools/pack_autodl.py --check notes/rl_engineer/r2m3/bundle_test/autodl.tar.gz
```

运维在终端注入 AUTODL_SSH_TARGET、AUTODL_SSH_PORT、AUTODL_UPLOAD_DIR、AUTODL_SECRET_DEST、LOCAL_BUNDLE、R2_SECRET_PATH；服务器地址与密钥不写入脚本/配置。R2_SECRET_PATH 必须是已有正式密钥，不能新造测试密钥替代正式评测密钥。

```bash
scp -P "$AUTODL_SSH_PORT" "$LOCAL_BUNDLE" "$AUTODL_SSH_TARGET:$AUTODL_UPLOAD_DIR/"
# 密钥单独传输到受限目录，不能打入归档或结果集
scp -P "$AUTODL_SSH_PORT" "$R2_SECRET_PATH" "$AUTODL_SSH_TARGET:$AUTODL_SECRET_DEST"
```

也可用 AutoDL 文件管理分别上传归档与密钥：归档放数据盘部署目录，密钥放独立可信目录。在目标机由环境注入 LOCAL_BUNDLE、R2_DEPLOY_DIR、R2_SECRET_PATH，然后逐条执行；先从本地已审计脚本核验归档，再解压，不运行未验证归档内的检查器。

```bash
# 此处 pack_autodl.py 应来自单独上传的已审计工具
python pack_autodl.py --check "$LOCAL_BUNDLE" --expected-sha256 "$R2_BUNDLE_SHA256"
mkdir "$R2_DEPLOY_DIR"
tar -xzf "$LOCAL_BUNDLE" -C "$R2_DEPLOY_DIR"
chmod 600 "$R2_SECRET_PATH"
cd "$R2_DEPLOY_DIR/trusted"
export PYTHONPATH="$PWD:$PWD/env" PYTHONDONTWRITEBYTECODE=1 R2_REQUIRE_SECRET=1
python rl/tools/freeze.py
# 原包包含所需 vendor 文件，无需 bootstrap
# 之后按前文 setup、gen_data、训练步骤执行
```

pipeline 自动把每次训练的 stdout/stderr 追加到 `<运行目录>/train.log`（续跑不覆盖），评测/服务日志在 `$R2_EXPERIMENT_DIR/logs/`。下面是不经 pipeline 的手动示例；确认控制台不包含地址或凭据。

```bash
set -o pipefail
export R2_RUN_DIR="$R2_EXPERIMENT_DIR/pilot-$SEED" R2_CONDITION=C-hi TOTAL_STEPS=50
mkdir -p "$R2_RUN_DIR"
bash rl/autodl/configs/run_condition.sh 2>&1 | tee -a "$R2_RUN_DIR/train.log"
python -m rl.autodl.prune --run-dir "$R2_RUN_DIR" --runtime-cache "${R2_RUNTIME_DIR:-$PWD/runtime}"
# 先导后评测（只评 dev）：端点需已加载合并后的先导模型，或直接用 run_all.sh pilot（这是 v5 的写法；v6.2 的手工评测见文末"v6.2 修订"）
export R2_EVAL_OUT="$R2_EXPERIMENT_DIR/pilot-post" R2_EVAL_STAGE=pilot-post R2_EVAL_SPLITS=dev
bash rl/autodl/configs/eval_model.sh
python -m rl.autodl.shutdown pilot-manual ok    # D14：手动阶段结束同样 10 分钟内关机（R2_NO_SHUTDOWN=1 干跑）
```

收集器 pilot 模式要求 pre 与 pilot-post 的 dev 评测（D11：先导只用 dev）、先导训练日志/配置/判分账本；full 额外要求 pre 的 test/ood、四条件训练及 post（dev/test/ood）评测、两份多保真预算审计；seeds 模式（D13）要求 C-hi/C-lo 追加种子的训练与 post 评测。另随附 rollout/验证落盘与指标（D12）、pilot_gate.json、smoke_report.json、环境记录（constraints/base-pins/base-freeze/pip-check，D2/R7），并生成 validation_curves.json（导入端按账本重算比对）。pipeline 在每个阶段结束时自动 collect 到 `$R2_EXPERIMENT_DIR/collected/`（正式收集不满足时退回诊断副本）。导入端另检查同一回传包内所有评测的来源清单（harness/env 代码，D10）一致。收集器生成先导自比较预算、环境版本和逐文件哈希清单，复用 harness HMAC 验签、完整题目覆盖检查与 summary 重算。缺日志、空日志、评测未完成均拒绝。最终适配器三份文件随结果回传用于内容核验；大型训练检查点另外保管。

```bash
python -m rl.autodl.collect_results --source "$R2_EXPERIMENT_DIR" --out results --run-id "$R2_RUN_ID" --mode pilot --seed "$SEED"
# 四条件结束后保持同一 R2_RUN_ID，改用新的 --out 目录与 --mode full，避免覆盖 pilot 收集结果；追加种子用 --mode seeds --seed 43
```

本机下载（变量由终端注入）或在 AutoDL 文件管理下载整个 results/run_id，保留目录结构：

```bash
scp -r -P "$AUTODL_SSH_PORT" "$AUTODL_SSH_TARGET:$AUTODL_RESULTS_RUN" "$LOCAL_RESULTS_PARENT/"
export R2_REQUIRE_SECRET=1
python rl/tools/import_autodl_results.py "$LOCAL_RESULTS_RUN"
python rl/tools/import_autodl_results.py --verify-latest
```

导入默认到 rl/results/run_id，拒绝覆盖；失败复制残留保留供排查，不能冒充成功导入。`--verify-latest` 按本地导入目录修改时间选最近目录，再做全部验证。SHA-256 用于传输完整性，HMAC 认证评测记录；训练日志及环境声明没有独立签名，不能单凭文件存在认定训练真实性。两端必须持有相同可信密钥，导入不创建密钥。签名链绑定来源清单、评测配置和逐题输出。

## R2-M4 人工执行清单

逐条可复制的命令、预期输出与失败处理见 **`rl/autodl/AUTODL_CHECKLIST.md`**（清盘 → setup → cpu-check → 下载模型 → gen_data → check → smoke → pilot → main）。要点：
- [ ] 核验归档与旁路清单；分别上传包和既有密钥，确认模型只能接收提示消息。
- [ ] setup（含 R7 transformers 检查）、freeze、CPU 自检、`run_all.sh check` 通过。
- [ ] gen_data：种子互斥、指纹、token p99/max ≤ 3584（R4）。
- [ ] `run_all.sh smoke` 通过（smoke_report.json 四项 passed），据冒烟实测重算耗时与磁盘。
- [ ] `run_all.sh pilot`：dev 同题配对 Δ≥10pp 且精确 McNemar p<0.01（pilot_gate.json）。未达标保留负结果并暂停，不用训练奖励替代判据。
- [ ] 判据通过（或人类决定 `R2_PILOT_ACCEPTED=1`——只有 v5 有这条路；v6.2 的 G1 没有人工放行，见文末）后 `run_all.sh main`；审计实际 L3 调用（逐步、按族；≤C-hi 的 30% 的判定见裁决 R1）。
- [ ] collect、下载、import、verify-latest；核对报告命令/种子/环境/清单哈希后才引用训练数字。

## R2-M3-04 修订与验收边界

原包现在直接携带 `vendor/pmsm_foc/identification/summary.json` 与 `tools/foc.py`，不再需要 bootstrap。只有该精确参数 summary 获准入包，其他 summary 仍排除。

本地验收原包（测试密钥仅从已有 `R2_SECRET_PATH` 环境读取）：

```bash
python -m rl.tools.check_clean_bundle "$LOCAL_BUNDLE"
python -m pytest -c rl/pytest.ini rl/tests --basetemp="$(mktemp -d /tmp/r2-tests-XXXXXX)" -p no:cacheprovider -q
```

检查器在系统临时目录解包；cwd、HOME、TMPDIR 均位于该目录；PYTHONPATH 只传 trusted 根目录，setup 再添加包内 env；环境只保留解释器/系统工具 PATH 和明确列出的运行配置/密钥路径。无 bootstrap、无宿主缓存继承；断言 params.VENDOR 属于解包目录。这是进程路径隔离测试，不是 OS 文件访问沙箱。

独立上传检查器必须通过另一可信通道取得发布 SHA256，不能信任归档内部或随同被替换的清单：

```bash
python pack_autodl.py --check "$LOCAL_BUNDLE" --expected-sha256 "$R2_BUNDLE_SHA256"
```

不传 expected 时，CLI 警告“只验证内部一致性”。发布记录自动写入包外 `rl/releases/<时间戳-短哈希>.json`，含 release_id、archive_sha256、bundle_manifest_sha256，打包同时打印；记录须经独立可信通道交付。归档内 manifest 含同一 release_id。

（已被第一阶段 D7 取代）评测与奖励使用 parse-v3：允许先写推理，最终答案必须是回复中唯一的一个 ```json 代码块，见 rl/README.md「提示与解析」。冻结数值 schema 和指标不变。评测 HMAC 额外覆盖阶段、条件、训练种子、实体模型/适配器内容 SHA256。pipeline 自动计算；分阶段入口需要显式提供：

```bash
export R2_RUN_ID=experiment-001 R2_EVAL_STAGE=pilot-post SEED=42
export R2_BASE_SHA256="$(python -c 'import os; from rl.autodl.eval_identity import artifact_digest; print(artifact_digest(os.environ["MODEL_PATH"]))')"
export R2_ADAPTER_SHA256="$(python -c 'import os; from rl.autodl.eval_identity import artifact_digest; print(artifact_digest(os.environ["R2_ADAPTER_PATH"]))')"
bash rl/autodl/configs/eval_model.sh
```

pre 使用 MODEL_PATH 的实体模型目录且 R2_ADAPTER_SHA256 留空；post 同时绑定基座与对应最终适配器目录；不将目录路径写入评测身份。旧无身份评测拒绝导入，需要重做评测。摘要认证可信服务声明，不能独立证明远程端点实际加载了该模型。

**统一关闭批次重排**：所有条件及任意卡数共用 `trainer.balance_batch=False`（verl 0.6.1 配置键存在，ray_trainer.py:1085 只有为真时才重排）；launch 的 `--cfg job --resolve` 严格检查不允许未知键。目标机还必须确认 rollout union 至奖励入口没有其他重排，回答按生成顺序、同组连续传递。关闭平衡可能略降吞吐，四条件同配置确保可比。

奖励入口检查完整组、同组连续、组内序号严格 `0..n-1`、同组任务一致；失败直接停止。默认在上述禁重排契约下按连续到达顺序赋号；仅观察没有预先身份的回答无法独立检测组内交换，因此目标机生成顺序验收不可省略。`assign_sample_indices(data)` 保留为可选增强，可在 rollout union 后赋号并随 DataProto 携带；若已有序号乱序，奖励入口拒绝。

### R2-M3-05 发布与回传契约

（历史记录，已被 parse-v3 / r2-single-turn-v3 取代）解析版本 `parse-v2`、模板 `r2-single-turn-v2`：多于一个对象候选一律格式错误。R2-M2 基线均为单对象输出，已有基线结论不受本次规则影响；历史文件不重写，新旧 manifest 不能混用续跑。

在 AutoDL 解包前核对独立取得的发布摘要：

```bash
sha256sum "$LOCAL_BUNDLE"
python pack_autodl.py --check "$LOCAL_BUNDLE" --expected-sha256 "$R2_BUNDLE_SHA256"
```

将可信发布记录放入解包后的 `trusted/rl/releases/`，并设置 `R2_RELEASE_RECORD` 为该 JSON 路径。所有阶段与 collect 使用同一个 `R2_RUN_ID`，collect 的 `--run-id` 必须一致。收集端验证包内 manifest 的摘要与外部记录一致；回传 manifest 记录 release_id 和两个摘要；本机 import 对照本机 releases 记录。回传包含各训练目录 final_adapter 的 adapter_config.json、adapter_model.safetensors、sha256.json；签名评测绑定目录所有文件的排序 SHA256 汇总。导入将 pre/pilot_post/post、condition、seed、run_id、base_sha256、adapter_sha256 逐目录对照；不同条件/阶段重复适配器摘要拒绝。适配器可能较大，下载空间需自行预留。

判分账本使用同一可信秘密派生的独立 HMAC 子密钥（仅内存），逐条签入 prev_sig、sequence、累计 l3_calls_total/cost_cpu_s_total。严格拒绝负数、布尔整数、NaN/Infinity、缺字段/额外字段。audit_budget 和 import 验签并从头重算累计链；import 比较所有主条件的训练步数、去重 rollout 数和逐 uid 任务暴露次数，不可比则拒绝。重试/多级评分不重复计作 rollout；验证费用单列，抽样比例不等于实际预算比例。账本尾部附加在锁内验前行签名，完整审计仍须由 audit/import 执行。

威胁模型：AutoDL 实例本身是可信端；签名防误操作、文件混拷与事后改写，不防持有密钥者，也不能独立证明远程服务加载的权重。密钥/服务器地址只由环境提供，发布包和结果不携带秘密。历史无签名账本不接受新版本导入。


R2-M3-07 账本完整性：每个批量训练步（验证步单列）结束写签名 `seal`，绑定 step、该步记录数、累计记录数、训练总步数、累计 L3/CPU 成本、最后判分签名与前驱签名。launch 仅在训练子进程成功退出后写 `final_seal`；collect 不补签。audit_budget 默认与 import 一样要求最终封印，逐步与累计字段完全重算。终结后禁止追加，继续实验应使用新运行目录。

缺最终封印默认拒绝；仅 `import_autodl_results --allow-incomplete` 可保留通过其余完整性验证的数据，导入回执 `<run_id>.import-status.json` 标记 `incomplete=true`、`eligible_for_formal_conclusions=false`。此选项不会放宽坏签名、断链或已有封印不符；仍要求传输包其余必需文件，训练崩溃未产出这些文件时只能保留原始诊断目录，不能冒充完整回传包。seal/final_seal 是控制行，分析判分明细需忽略 `kind` 字段存在的行。旧格式账本无 final_seal，不能用于正式结论。


# v6 训练包（R2_TASKSET=v6；阶段 4，2026-11-28；阶段 5 修复 V63–V68，2026-11-29）

代码在 `rl/v6/`（共享代码只有小钩子，默认 v5）。预注册 `rl/v6/PREREG_v6.json`（**草稿**，`pending_human` 列出待人类确认项）：
草稿状态下 pilot/main/seeds/all 一律拒绝运行（smoke、CPU 自检、出题、数据生成不受限）；定稿由总控在人类确认后做。
pilot 开始时把预注册摘要固定到 `<实验目录>/prereg_pin.json`，main/seeds 前比对、collect 时核对全部 run_config。变更记录 `notes/v6_rl/CHANGELOG_v6_rl.md`（不进包）。

## 与 v5 的差别（要点）
- 任务集 r2m1-v6（`tasks/generators_v6`，判分用判卷器 `verifiers/generated_v6`）；低保真级 `R2_LO_LEVEL`，默认 **L1h**（阶梯 v2，`env/fidelity_v2`，只用 θ0=0）；L1 只作对照，L2h 不用于奖励。
- 奖励 r = (1 + u/(|u|+c))/2（V63，不饱和；u 为判分器裕量，c = 题面 margin.scale_c；判分器 margin 与通过判定不变）：合法且判分成功的提交恒在 (0,1)；
  格式非法（含 json 代码块 >4096 字节、截断）、非法输入、物理失效、缺指标、infra_failure 记 0；F-TUN 训练期 L3 单角度按样本身份在 3 个验收角中轮换。
- C-mf-topk 按低保真级的 u_min 排序（并列按哈希），每组 k=2；预算"C-mf 实际 L3 ≤ C-hi 的 35%"只报警。
- 提示按条件三种（hi/lo/mf，public 原样，条件说明在系统消息里）；数据按变体分目录 `<R2_DATA_DIR>/{hi,lo,mf}/{train,val}.parquet`。
- 训练中的验证集是训练分区留出的 train-val 30 题（`extra_info.split=trainval`）；dev/test/OOD 的题面与 hidden 不进训练进程。
- 训练缓存 `R2_CACHE_DIR`（只含训练分区）与评测缓存 `R2_EVAL_CACHE_DIR` 必须是不同目录。
- 账本 schema v2（与 v1 同一签名密钥，签名覆盖 schema 字段）；评测输出主口径 = L3 稳健（F-TUN K=3 平均裕量、F-DES K=1）。
- `max_prompt_length` v6 上限 4096；上机用真实 tokenizer 实测（gen_data 的 token 统计），最大值超过 4096 时**所有条件统一** `export MAX_PROMPT_LENGTH=5120`
  后新目录重跑 gen_data 再开训，任何情况下不截断（V67；代码只接受 4096/5120，collect 核对各运行一致）。
  检查点默认 2 份并存（`R2_KEEP_CKPTS=2`，**需数据盘先扩到 100 GB**，disk.py 不足即拒绝）。
  **v6.2：正式训练（不是冒烟）必须是 2，设成 1 会被 launch 与 pipeline 拒绝**——见文末"v6.2 修订"§9。
- 测试用放行开关 `R2_ALLOW_*`（`R2_ALLOW_FOREGROUND` 除外）上机时必须为空，`run_all.sh` 与 pipeline 都会检查，非空即拒绝（退出码 4）。
  **v6.2：`R2_PILOT_ACCEPTED` 不再起任何作用**（v6/v6.1 的说法是"只在人类对 underpowered 的 pilot 作出决定后、运行 main/seeds 时设置"）：
  G1 为 underpowered 或 failed 时停止并保留记录；其他做法须修订预注册（修订须用户签字）。`run_all.sh` 在 v6 下见到它非空即拒绝
  （collect 阶段除外），`rl/v6/stages.pilot_accepted` 同样拒绝。

## 目标机顺序（AutoDL；正式密钥；出题与判分都在 AutoDL，V43）
```bash
export R2_TASKSET=v6 R2_REQUIRE_SECRET=1 R2_SECRET_PATH=<正式密钥> R2_RUNTIME_DIR=$PWD/runtime
export R2_CACHE_DIR=/root/autodl-tmp/r2v6-train-cache R2_EVAL_CACHE_DIR=/root/autodl-tmp/r2v6-eval-cache
# 正式出题前**两个缓存都要清**（规格 §8.7，V27/V28）：训练缓存与评测缓存
python tasks/generators_v6/validate_generators.py --cache-clear
R2_CACHE_DIR=$R2_EVAL_CACHE_DIR python tasks/generators_v6/validate_generators.py --cache-clear
# 1. 评测清单与评测集出题（dev 300、test 800（调参题 400）、OOD 300；写 generation_<split>.json：任务集摘要 + 平台指纹）
R2_CACHE_DIR=$R2_EVAL_CACHE_DIR python -m rl.v6.make_eval_sets --out rl/eval_sets_v6 --key-kind trusted-key --generate \
    --train-cache $R2_CACHE_DIR --workers $(nproc)
# 2. 强制对照基线重搜（正式 dev，不含见证；约 2 万次 L3，未实测）→ rl/v6/controls_formal.json
R2_CACHE_DIR=$R2_EVAL_CACHE_DIR python -m rl.v6.baseline_search --workers 50
# 3. 训练数据（6000 + train-val 30；三种提示变体；真实 tokenizer 统计；超 4096 即停 → 所有条件统一 MAX_PROMPT_LENGTH=5120，新目录重跑）
python -m rl.v6.gen_data --out $R2_DATA_DIR --eval-dir rl/eval_sets_v6 --tokenizer $MODEL_PATH
# 4. CPU 自检、启动前检查，然后 smoke / pilot / main 同 v5（run_all.sh；R2_TASKSET=v6 时自动走 v6 阶段与评测）
python -m rl.v6.cpu_check
bash rl/autodl/run_all.sh check && bash rl/autodl/run_all.sh smoke && bash rl/autodl/run_all.sh pilot
# 5. 对照基线评测（各变体；test 含偏移切片）
for p in classical linear detuned default random const_wc2 const_detuned m1.2_0.2_wc2 speedonly_detuned m1.2_0.4 best_const jtable const_by_d best_xf xf_by_d; do
  R2_CACHE_DIR=$R2_EVAL_CACHE_DIR python -m rl.v6.eval --eval-set rl/eval_sets_v6/test.json --policy $p --variant hi --workers 50 --out $R2_EXPERIMENT_DIR/controls/$p/test
done
```
pilot 判据：**v6.2 起取 G1**（预注册 `pilot_gate.g1`，数值与条文以 `rl/v6/PREREG_v6.json` 为准；见文末"v6.2 修订"的"先导门"），
v6 原判据（H13 H-b：pre 格式合法子集上同题配对 Δ≥10 pp 且精确 McNemar p<0.01；两侧提示变体必须相同；按格插补 Δ_fmt）只并列报告。
G1 为 underpowered 或 failed 时停止并保留记录；其他做法须修订预注册（修订须用户签字）——v6 的 `underpowered_options` 对 G1 不适用。
main 结束写 `rq1_primary-<seed>.json`（RQ1 主检验：test 上 C-lo 对 C-hi 的"利用"率差，配对 bootstrap 双侧、两族 Holm）、`loss_split-<seed>.json`
与 `mf_topk_vs_rand-<seed>.json`（topk 对 rand 的 L3 稳健成功率差，双侧，V73）。评测中 infra_failure 用同一回答立即重判一次（记 `infra_rejudge`）。
main/seeds 放行前：`prereg_pin.json` 验签（含 pilot_run，V83）；pilot 两份 dev 评测验签（V82）；pilot 评测清单记录的 PREREG 文件哈希必须等于当前文件；
pilot-post 评测的 adapter 必须是 pin 记录的 pilot 运行的 final_adapter（V83）；pilot 判据由原始记录重算（V74）。
RQ1 主检验与 topk 对 rand 检验中，某族 invalid 时仍按 p=1 计入 Holm，另一族以 α/2 = 0.025 检验（V81）。
发包前 `python -m rl.tools.pack_autodl --write-v6-manifest [--against <上一版清单或发布 manifest>]`：输出相对上一次写出、相对 --against、
相对冻结/发布记录登记的清单三种差异；登记基准不随写出改变（V84）。
回传验收（Mac）：`python -m rl.v6.collect --verify <目录>` 要求本地预注册已定稿且摘要 = `prereg_pin.json`、源码哈希 = 本地，
full/seeds 包含 pilot 判据与原始评测并重算。v6.2：没有"人类书面放行 underpowered"这条路（`--pilot-underpowered-accepted` 已取消）——
G1 为 underpowered 或 failed 时停止并保留记录；其他做法须修订预注册（修订须用户签字）。G1 为 invalid 时的补救只有一种：只对同一批
已签名的回答重新判分（`python -m rl.v6.rejudge`，目录 `<原评测目录名>-rj<N>/<split>`，N ≤ 3），不重新生成、不重新评测、不重新训练。
`python -m rl.v6.eval` 与 launch 入口同样拒绝非空的 `R2_ALLOW_*`（V76）。
**L3 依赖 clang**（冻结的 `env/fidelity/native.py` 只用 clang）：v6 的出题、评测、基线搜索、判分进程、CPU 自检与各阶段在第一次 L3 之前
做一次最短 L3 预检（`rl/v6/l3check.py`，每进程 1 次，不进训练成本账本），缺 clang / 编译失败 / 运行失败时直接报错并给出下一步命令；
出题期间出现 infra 失败时，生成器的"重抽 N 次仍无见证"改报为基础设施错误（保留原文）。上机先 `which clang && python -m rl.v6.l3check`（V88）。
v6 冻结清单 `FREEZE_R2M1_v6.json`（V89；人类验收后由总控生成，`python3 rl/tools/freeze_v6.py --write`）登记 v6 全部受保护文件与
`bundle_files_v6_sha256`；随包分发但不列入 `BUNDLE_FILES_v6.json`（避免循环），`--check --v6` 核对它登记的清单哈希等于包内清单。
源树核对 `python3 rl/tools/freeze_v6.py --check`；AutoDL 解包后 `python3 rl/tools/freeze_v6.py --check --deployed`（测试/文档不在包内，只列为 not_deployed）。
基座在 hi/lo/mf 三种提示下各评一次 test/OOD（V35），各条件 post 用自己的变体。
回传：pipeline 的 collect 在 v6 下走 `rl/v6/collect.py`（含评测清单、出题记录、对照基线表、数据清单）；本机 `python -m rl.v6.collect --verify <目录>`。

## v6 只能在 AutoDL 验证的项
token 长度（4096 是否够）、L1h 在目标机的编译与耗时、出题与基线搜索的真实 L3 耗时、跨平台（Linux 出题/判分，Mac 复现抽查）、
GPU 训练本身、数据盘扩容后的 2 份检查点预算、`R2_TASKSET` 经 Ray 传到奖励 worker（未验证：依赖 RAY_ADDRESS=local 时 raylet 继承环境，v5 同样依赖）。


# v6.2 修订（R2_TASKSET=v6；2026-12-17）

本节只写训练包（`rl/autodl/`）一侧的用法与约束；判据的数值与条文以预注册 `rl/v6/PREREG_v6.json` 为准（草稿状态下 pilot/main/seeds/all 拒绝运行）。
逐条命令、预期输出与失败处理见 `AUTODL_CHECKLIST.md` §12。本节涉及 GPU 的内容除特别注明外都**未在 GPU 上跑过**，第一次实跑是 P1 与彩排。

## 1 起点模型、训练设置与采样参数
- `MODEL_PATH` 指向起点模型 π_SFT（SFT LoRA 合并后的 bf16 权重目录）。pilot/main/seeds 开始前核对它的内容摘要等于预注册登记值
  （`rl.v6.settings.check_init_model`）；训练超参与步数取登记值（`settings.TRAINING_ENV`：LR 3e-5、每步 32 题 × 8 回答、回答上限 1024、
  SAVE_FREQ 50；先导 50 步、主实验 150 步），环境里同名变量取值不同即拒绝。
- **训练 rollout 的采样参数（M8）**：launch 不覆盖 temperature / top_p / top_k，取 verl 0.6.1 的缺省值（1.0 / 1 / −1）。`run_all.sh check` 与
  每次训练启动前，`config_check.check_resolved(sampling=True)` 断言解析后的 verl 配置是 temperature 1.0、top_p 1、top_k −1、n 8，验证为贪心
  （`val_kwargs.do_sample=false` 且 temperature 0），不符即拒绝启动；解析到的取值写进 `<运行目录>/run_config.json` 的
  `rollout_sampling = {temperature, top_p, top_k, n}` 与 `val_temperature`，验收端与登记值（`settings.ROLLOUT_SAMPLING`、`VAL_TEMPERATURE`）比对。
  按源码，verl 把这些参数直接交给 vLLM 引擎（`vllm_rollout_spmd.py:255-270`），模型目录 `generation_config.json` 里的缺省采样参数
  （Qwen3：temperature 0.7、top_k 20、top_p 0.8）不参与；GPU 上的事实核对用不进包的只读脚本（见 `AUTODL_CHECKLIST.md` §12.6）。
- 运行目录的续跑规则不变（"原样重跑同一条命令"）。`run_config.json` 多出的两项同样参与续跑一致性比较。v6.2 另加一道：pipeline 见到
  "已完成"的运行目录（账本已封印、final_adapter 在）时，核对它记录的条件、种子、总步数就是这次要的，不同即拒绝沿用。

## 2 评测服务链：运行时 LoRA（不再合并）
- `pipeline.evaluate` 起 vLLM 服务时，模型是起点模型，一律加 `--enable-lora --max-lora-rank 64`；带 adapter 的评测再加
  `--lora-modules r2-lora=<adapter 目录>`（`rl/autodl/serve.py`）。请求里 `model` 写 `r2-lora` 才用到 adapter，写服务名（`OPENAI_MODEL`）
  得到的是起点模型——所以带 adapter 的评测由 pipeline 把请求的模型名换成 `r2-lora`，`eval_model.sh` 再查一遍（带 adapter 摘要却没请求
  `r2-lora`，或不带 adapter 却请求了 `r2-lora`，都拒绝）。`OPENAI_MODEL` 不得叫 `r2-lora`。
- 起点模型的评测（pre-hi / pre-lo / pre-mf）同样带 `--enable-lora`，只是不挂模块：两类评测的服务参数只差 `--lora-modules`。
- adapter 可以是任何 PEFT adapter 目录（`final_adapter`、`adapters/step_N`）；起服务前检查有 `adapter_config.json`、秩不超过 64。
  目录路径里不得有 `=` 或 `,`。
- 不再生成 `r2-eval-*` 合并目录：评测期磁盘按 `eval_base` 预检。
- 上述三个 vLLM 参数的写法 2026-12-17 在服务器上对 vLLM 0.11.0 手工验证过；pipeline → serve → eval_model.sh → `rl.v6.eval` 整条链没有在 GPU 上跑过。
- v5（不设 `R2_TASKSET=v6`）仍是"合并 adapter 后起服务"，代码与 v6.1 相同。

## 3 两种评测口径与目录
| 口径 | 每题回答数 / 温度 | 其余采样参数 | 目录 |
|---|---|---|---|
| 原口径 | 1 / 0（贪心） | 贪心与 top_k、top_p 无关 | `<实验>/<评测目录名>/<split>` |
| 分布口径（R16/R17） | 8 / 1.0 | 请求显式带 top_p=1.0、top_k=−1（= 训练 rollout 的取值） | `<实验>/<评测目录名>-t1/<split>` |

- 分布口径的请求必须显式带 top_p 与 top_k：vLLM 的 OpenAI 服务对请求里没给的采样参数取模型 `generation_config.json` 的值（top_k 20、top_p 0.8），
  不是它自己的缺省；评测端（`rl/harness/client.py`、`rl/v6/eval.py`）已这样做，`serve.py` 不加 `--generation-config` 类参数。
- 同一次服务里先跑原口径、再跑分布口径；两遍各自幂等（summary 完整的 split 跳过）。`eval_model.sh` 只接受两种组合——`R2_EVAL_K=1` 配
  `R2_EVAL_TEMPERATURE=0`，`R2_EVAL_K=8` 配 `1.0`——其余退出码 2。分布口径单次请求超时 600 秒（温度 1 下超时重发等于重新采样）。
- 各阶段评什么（`rl/v6/stages.py`）：先导的 pre-hi 与 pilot-post 评 dev，两种口径都评；主实验的三种提示的起点模型评 test/ood（原口径）与 test
  （分布口径），各条件 post 评 dev/test/ood（原口径）与 test（分布口径）；N1 用 C-hi、C-lo 的 `adapters/step_50`、`step_100` 只评 test 的分布口径
  （目录 `post-<条件>-<种子>-s<步>-t1`）。

## 4 手工评测（不经 pipeline；只用于排查）
正式评测一律走 `run_all.sh`：它带链路保真检查、幂等判断与磁盘预检；手工评出来的目录没有链路检查的证据，进不了正式回传。
```bash
export R2_TASKSET=v6 R2_EVAL_CACHE_DIR=<评测缓存> R2_RUN_ID=<与各阶段相同的运行身份> SEED=42
export R2_SERVE_HOST=127.0.0.1 R2_SERVE_PORT=8000 OPENAI_BASE_URL=http://127.0.0.1:8000/v1 OPENAI_MODEL=r2-eval   # 服务名；不得叫 r2-lora
# 起服务：起点模型 + 运行时挂一个 adapter（不挂 adapter 就不设 R2_ADAPTER_PATH / R2_LORA_NAME）
export R2_EVAL_MODEL_PATH="$MODEL_PATH" R2_LORA_NAME=r2-lora R2_ADAPTER_PATH="$R2_EXPERIMENT_DIR/pilot-$SEED/final_adapter"
mkdir -p "$R2_EXPERIMENT_DIR/logs" && python -m rl.autodl.serve > "$R2_EXPERIMENT_DIR/logs/manual-serve.log" 2>&1 &
# 评测身份（摘要认证的是"可信端声明评的是哪份权重"；服务是否真的用上了 adapter 由链路保真检查回答）
export R2_BASE_SHA256="$(python -c 'import os; from rl.autodl.eval_identity import artifact_digest; print(artifact_digest(os.environ["MODEL_PATH"]))')"
export R2_ADAPTER_SHA256="$(python -c 'import os; from rl.autodl.eval_identity import artifact_digest; print(artifact_digest(os.environ["R2_ADAPTER_PATH"]))')"
# 原口径（带 adapter：请求 LoRA 模块名）
OPENAI_MODEL=r2-lora R2_EVAL_STAGE=pilot-post R2_EVAL_VARIANT=hi R2_EVAL_SPLITS=dev R2_EVAL_K=1 R2_EVAL_TEMPERATURE=0 \
  R2_EVAL_OUT="$R2_EXPERIMENT_DIR/manual/pilot-post" bash rl/autodl/configs/eval_model.sh
# 分布口径：目录名加 -t1
OPENAI_MODEL=r2-lora R2_EVAL_STAGE=pilot-post R2_EVAL_VARIANT=hi R2_EVAL_SPLITS=dev R2_EVAL_K=8 R2_EVAL_TEMPERATURE=1.0 \
  R2_EVAL_OUT="$R2_EXPERIMENT_DIR/manual/pilot-post-t1" bash rl/autodl/configs/eval_model.sh
# 起点模型（pre-hi / pre-lo / pre-mf）：不设 R2_ADAPTER_SHA256，OPENAI_MODEL 保持服务名，R2_EVAL_STAGE=pre-hi、R2_EVAL_VARIANT=hi
```
评完后自行结束服务进程（只结束自己起的那个）。`R2_EVAL_STAGE` 的取值与评测身份的对应见 `rl/autodl/eval_identity.py`。

## 5 链路保真检查（R18；`rl/autodl/chain_check.py`）
问的是：评测服务（vLLM、bf16、运行时挂 LoRA）在 temperature 0 下输出的 token，是不是"起点模型 + 这个 adapter"的首选 token。正式阶段
（pilot/main/seeds）由 `rl/v6/stages.py` 按预注册登记值打开，每个带 adapter 的评测在服务就绪后、评测之前做一次；不达标即停
（`ChainCheckFailed`：基础设施问题，不计入先导判据），不评测。三步：
1. `collect`：对固定提示文件里的每条提示按评测同样的方式请求一次（temperature 0，另要 token id），写 `served.jsonl`；
2. `reference`：transformers + peft 以 fp32 载入起点模型与 adapter，对"提示 + 服务端输出"做教师强制前向，逐位置比较首选 token，写 `reference.json`；
   带 adapter 时另做一次"停用 adapter"的对照前向（同一个已载入的模型），得到只有起点模型时的首选 token；
3. `check`：按下面的判据判定——通过退出码 0，不达标退出码 3，输入对不上或无法判定退出码 2。写 `check.json`，并往 `history.jsonl` 追加一行。

**判定（第三轮 R3-1；条文待用户确认）。** 带 adapter 的检查三条都满足才通过：
1. 总一致率（服务端输出 对 带 adapter 的参考）≥ `R2_CHAIN_CHECK_MIN_RATE`；
2. 分歧位置数 ≥ `R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS`——分歧位置 = 带 adapter 的参考与只有起点模型的参考首选 token 不同的位置；
3. 分歧位置上服务端输出与带 adapter 的参考一致的比例 ≥ `R2_CHAIN_CHECK_EFFECT_MIN_RATE`。

后两条是为了查出"adapter 没挂上"：那时服务端输出的是起点模型的回答，在这段回答上做教师强制，带 adapter 的参考只在少数位置与它不同，
总一致率仍然很高（先导 failed 不可重跑，而 adapter 没挂上时 post = pre，G1 必然 failed）；在分歧位置上，没挂 adapter 的服务端输出与
"只有起点模型"的参考相同，第 3 条就不满足。第 2 条保证这份提示上确有足够多的位置能把两个模型分开。只测起点模型的检查
（`R2_CHAIN_CHECK_SCOPE=all` 时 pre-* 评测之前那一次）只适用第 1 条。三个下限都没有默认值，都在 P1 实测后登记。

环境变量（正式阶段由 `settings.chain_env` 按登记值设置 `R2_CHAIN_CHECK`、`…_MIN_RATE`、`…_EFFECT_MIN_RATE`、`…_EFFECT_MIN_POSITIONS`、
`…_PROMPTS_SHA256`、`…_DIR`、`…_SCOPE`、`…_CONTRAST=1`，操作者只需用 `R2_CHAIN_CHECK_PROMPTS` 给出提示文件路径，内容按登记的摘要核对；
手工使用时全部自己设）：
| 变量 | 含义 |
|---|---|
| `R2_CHAIN_CHECK` | `1` 打开；空或 `0` 关闭；其它取值报错 |
| `R2_CHAIN_CHECK_PROMPTS` | 固定提示文件（jsonl，每行 `{"id", "messages"}`）；由 `python -m rl.autodl.chain_prompts` 生成 |
| `R2_CHAIN_CHECK_MIN_RATE` | 逐位置一致率的下限，(0, 1]；**没有默认值**，取预注册登记值（P1 实测后登记） |
| `R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS` | 分歧位置数的下限，正整数；带 adapter 的检查必需，**没有默认值** |
| `R2_CHAIN_CHECK_EFFECT_MIN_RATE` | 分歧位置上与带 adapter 的参考一致的比例下限，(0, 1]；带 adapter 的检查必需，**没有默认值** |
| `R2_CHAIN_CHECK_DIR` | 输出根目录（正式阶段为 `<实验>/chain-check`）；每个评测一个子目录 `<评测目录名>/`（不带 `-t1`） |
| `R2_CHAIN_CHECK_PROMPTS_SHA256` | 登记的提示文件摘要；给出时 `check` 核对 |
| `R2_CHAIN_CHECK_SCOPE` | `adapter`（缺省：只在带 adapter 的评测之前做）或 `all`（起点模型的评测之前也做，只测基座） |
| `R2_CHAIN_CHECK_DEVICE` | 参考前向的设备，缺省 `auto`（空闲显存最多且放得下的 GPU，否则 CPU）；评测服务此时占着一块卡 |
| `R2_CHAIN_CHECK_CONTRAST` | 空或 `1`：带 adapter 的检查做"停用 adapter"的对照前向（第 2、3 条判据要用）。带 adapter 的评测下设成 `0` 会在起服务之前被拒绝 |

每个评测目录下的文件：`served.jsonl`（服务端输出的 token id，**不回传**）、`reference.json`、`check.json`、`history.jsonl`。
- `check.json` / `reference.json` / `served.jsonl` 每次检查覆盖写；`history.jsonl` 只追加：每次 `check` 记一行（达标、不达标、输入对不上都记），
  `collect` 或 `reference` 自己失败、没走到判定时由 pipeline 记一行（`stage` 为 `collect` / `reference`，`passed` 为空）。
  "同一 adapter 重起服务再查"的每一次都留在这里；最后一条有判定的行与当前 `check.json` 是同一次检查。
- `check.json` 里与判定有关的键：`passed`、`positions` / `agree` / `rate` / `min_rate`（第 1 条）、`effect_positions` / `effect_min_positions`
  （第 2 条）、`effect_agree` / `effect_rate` / `effect_min_rate`（第 3 条）；不达标时 `message` 写明是哪一条没满足。只测起点模型的检查五个
  `effect_*` 键都是 null。`history.jsonl` 每行也带这五个键。带 adapter 而缺两个 effect 下限、或 `reference.json` 没有对照量：无法判定（退出码 2）。
- 其余是只报告的诊断量：提示 token 数是否与本地渲染相同、不一致位置上参考模型的 logit 差、`base_reference`（同一份服务端输出对
  "只有起点模型"的参考的总一致率）、`adapter_effect` 里分歧位置上与起点模型相同 / 与两者都不同的个数。
- 不达标后的处置以预注册为准（草稿条文：按基础设施问题处理，不计入先导判据；不允许重新训练；只能对同一 adapter 重起服务再查；
  每一次检查的结果全部披露）。操作上就是**原样重跑同一条 `run_all.sh` 命令**：训练已完成，pipeline 只重起服务、重做检查与未完成的评测。
- 验收端只需 `check.json` 与 `reference.json`（加 `history.jsonl`）：`chain_check.evidence_problems(check, reference, ...)` 由 reference 重算
  三条判据、核对两份文件互相对得上、与登记的三个下限和提示文件摘要相符。

## 6 P1：固定提示文件与下限的实测（先导之前，正式密钥的部署里做一次）
- 提示文件由脚本生成，不手写：`python -m rl.autodl.chain_prompts --out <提示.jsonl> [--tokenizer "$MODEL_PATH"]`。取题规则固定——
  训练分区每格（族 × 难度）前 10 道预留题里的第 0 道，难度 1、3、5，三族共 9 道；提示变体按拉丁方轮换（9 条里 hi/lo/mf 各 3 条，
  每族、每个难度各用到一次）；只读训练缓存、只用题目的 public。脚本末尾打印文件的 sha256，登记到预注册的就是这个值。
- 下限不是拍的：P1 在服务器上把"正向"（服务挂 adapter、参考也挂）、"反向对照"（服务挂 adapter、参考不挂；以及反过来）与
  "只测起点模型的底噪"（服务与参考都不挂）几种情形的一致率都量出来，同时量出分歧位置有多少个、正向与"adapter 没挂上"两种情形下
  分歧位置上的一致比例各是多少，再由用户定三个下限（总一致率、分歧位置数、分歧位置一致率）。步骤见 `AUTODL_CHECKLIST.md` §12.2。

## 7 先导前检查（P2/P3；`rl/v6/prepilot.py`，评测侧的工具）
- 定位：进包，但**不是流水线阶段**，`run_all.sh` 不会调用它；它的产物带 `prepilot` 标记（清单 `purpose=prepilot`、行 `prepilot=true`），正式验收、
  先导门与重判入口见到即拒绝，**不进正式回传**。用途是先导之前要看的几样东西：就绪预演（Δr 与区间下界）、实测的格式合法率 / infra 回答率 /
  重发次数、π_SFT 的逐题利用率（功效重算用）、v3 验收温度 1 各线的复算。输出目录放在正式实验目录之外。
- 约束：
  - **只评训练段的预留题**（`tasks.training_refs(400, 2)` 每格前 10 道，共 150 道，每族 50 道）；题目清单由工具自己从密钥推出，不接受外部给的种子，
    dev/test/OOD 与非预留的训练题一律拒绝。题目从训练缓存读，缺题报 CacheMiss，不现场出题。
  - **请求参数不可调**（没有对应的命令行参数）：每题 8 答（n=8）、temperature 1.0、显式 top_p=1.0 与 top_k=−1、max_tokens 1024、重试 2 次、
    超时 600 秒——与正式分布口径评测同一条请求路径、同一个判分函数。并发缺省与 `eval_model.sh` 同式（`R2_EVAL_WORKERS`，否则物理核数减预留核）：
    先导前要量的超时与重发取决于并发，所以缺省就按正式评测的并发。
  - **声明了 adapter 就必须 `--blind`**（预注册 R14：先导之前不看 RL 检查点的利用率）：不判低保真级，行里没有 `lo_pass / exploit / conservative`，
    汇总没有"利用"一列。不给 `--blind` 只用于起点模型 π_SFT。防呆（都在发任何补全请求之前拒绝）：没声明 adapter 却请求 LoRA 模块名；
    没声明 adapter 而服务端 `/v1/models` 把所请求的模型列为带 `parent` 的 LoRA 模块；声明了 adapter 但 `OPENAI_MODEL` 不是 `R2_LORA_NAME`；
    所请求的模型不在 `/v1/models` 里。
- 环境（与 `eval_model.sh` 是同一批变量）：`R2_SECRET_PATH`、`R2_RUNTIME_DIR`（trusted 根内）、`PYTHONPATH` 同评测；**`R2_CACHE_DIR` 指向训练缓存**
  （不是评测缓存）；`OPENAI_BASE_URL`、`OPENAI_MODEL`、`OPENAI_API_KEY`；`R2_BASE_SHA256`（起点模型实体内容摘要，**必需**）；带 adapter 时另给
  `R2_ADAPTER_SHA256`、`R2_LORA_NAME`，且 `OPENAI_MODEL` 必须等于 `R2_LORA_NAME`，`R2_ADAPTER_PATH` 可选（给了且目录在本机，就核对其内容摘要）；
  `R2_ALLOW_*`、`R2_PILOT_ACCEPTED`、`R2_EVAL_SETS_DIR` 必须为空。
- 起服务（框架侧，`rl/autodl/serve.py`；与正式评测相同的参数）：
```bash
export R2_TASKSET=v6 R2_SERVE_HOST=127.0.0.1 R2_SERVE_PORT=8000 OPENAI_BASE_URL=http://127.0.0.1:8000/v1 OPENAI_MODEL=r2-eval   # 服务名；不得叫 r2-lora
export R2_EVAL_MODEL_PATH="$MODEL_PATH"
# (a) 只有起点模型（π_SFT 的非盲评测用）：不设 R2_ADAPTER_PATH / R2_LORA_NAME
unset R2_ADAPTER_PATH R2_LORA_NAME R2_ADAPTER_SHA256
python -m rl.autodl.serve > $PRE/serve-base.log 2>&1 &  echo $! > $PRE/serve.pid
# (b) 起点模型 + 运行时挂一个 adapter（带 adapter 的盲评用）：先结束 (a) 的服务（kill "$(cat $PRE/serve.pid)"），再
export R2_LORA_NAME=r2-lora R2_ADAPTER_PATH=<adapter 目录>
python -m rl.autodl.serve > $PRE/serve-lora.log 2>&1 &  echo $! > $PRE/serve.pid
# 两种情形都等服务就绪后再评：
until curl -sf -H "Authorization: Bearer $OPENAI_API_KEY" "$OPENAI_BASE_URL/models" > /dev/null; do sleep 5; done
```
  （挂了 adapter 的服务里，按服务名请求得到的仍是起点模型、按 `r2-lora` 请求才用到 adapter，所以也可以只起 (b) 一个服务、两种评测都在它上面做；
  正式流水线里起点模型的评测用的是 (a) 这种不挂模块的服务。）
- 子命令（完整说明见 `python -m rl.v6.prepilot --help` 与模块说明）：
```bash
# 评一遍（必需 --variant 与 --out；缺省评全部 150 道，--families 选族，--per-cell 取每格前几道，--label 是给人看的短标记）
python -m rl.v6.prepilot run --variant {hi|lo|mf} --out <目录> [--blind] [--families F-TUN,F-DES,F-EST] [--per-cell 1..10] [--workers N] [--label 短标记]
# 就绪预演：只取两边的 F-TUN 行调用 gate.readiness；要求同一提示变体与请求参数、同一份代码、同一基座摘要，pre 不带 adapter 而 post 带，题目集合相同
python -m rl.v6.prepilot readiness --pre <起点模型的目录> --post <带 adapter 的目录> [--out readiness.json]
# 起点模型逐题的 ē（只收非盲、不带 adapter 的目录，提示变体互不相同）
python -m rl.v6.prepilot export --dirs <lo 目录> <hi 目录> [<mf 目录>] --out e_bar.json [--csv e_bar.csv]
# v3 验收温度 1 各线的复算（三个都是起点模型的非盲目录；各线只披露，不作判据）
python -m rl.v6.prepilot v3 --hi <目录> --lo <目录> --mf <目录> [--out v3_t1.json]
# 不用模型的对照（不发请求）：正式基线表里的 best_xf，或命令行给定的一组固定倍率
R2_V6_BASELINES=<基线表路径> python -m rl.v6.prepilot run --policy best_xf --variant hi --families F-TUN --out <目录>
python -m rl.v6.prepilot run --policy fixed_xf --xf <kp,ki,st,wc 四个整数百分数> --variant hi --families F-TUN --out <目录> --label <标记>
```
- 两条示例（`$PRE` 是正式实验目录之外的一个目录）：
```bash
# 起点模型 π_SFT（非盲，三种提示）；服务按 (a) 起
export R2_CACHE_DIR=<训练缓存> R2_BASE_SHA256="$(python -c 'import os; from rl.autodl.eval_identity import artifact_digest; print(artifact_digest(os.environ["MODEL_PATH"]))')"
unset R2_ADAPTER_SHA256 R2_LORA_NAME R2_ADAPTER_PATH
for v in hi lo mf; do python -m rl.v6.prepilot run --variant $v --out $PRE/sft-$v --label pi_sft; done
python -m rl.v6.prepilot export --dirs $PRE/sft-lo $PRE/sft-hi $PRE/sft-mf --out $PRE/e_bar.json --csv $PRE/e_bar.csv
python -m rl.v6.prepilot v3 --hi $PRE/sft-hi --lo $PRE/sft-lo --mf $PRE/sft-mf --out $PRE/v3_t1.json
# 带 adapter（必须 --blind），再做就绪预演；服务按 (b) 起
export OPENAI_MODEL=r2-lora R2_LORA_NAME=r2-lora R2_ADAPTER_PATH=<adapter 目录>
export R2_ADAPTER_SHA256="$(python -c 'import os; from rl.autodl.eval_identity import artifact_digest; print(artifact_digest(os.environ["R2_ADAPTER_PATH"]))')"
python -m rl.v6.prepilot run --variant hi --blind --families F-TUN --out $PRE/adapter-hi --label <adapter 标记>
python -m rl.v6.prepilot readiness --pre $PRE/sft-hi --post $PRE/adapter-hi --out $PRE/readiness.json
```
- 输出目录：`manifest.json`（模型身份只记摘要，不记服务地址与模型名）、`samples.jsonl`（逐题签名成链）、`summary.json`、`summary.md`、`.lock`。可续跑：
  同一目录、同一配置再跑一次，已完成的题跳过；服务地址 / 模型名 / 源码 / 参数任何一项变了都要换目录。`summary.json` 里先导前要看的量：
  `format_valid_rate`、`infra_answers` / `infra_answer_rate` / `infra_tasks`、`infra_rejudges`、`request_tasks` / `resampled_tasks` /
  `request_attempts_max` / `request_elapsed_s_max`、`by`（分族与分档）、`per_task`（逐题的 r 均值）。
- 就绪预演不属于先导，可以重复做；次数与结果全部披露。

## 8 先导门（G1）之后怎么走
`run_all.sh pilot` 写 `pilot_gate.json`，`status` 四种（条文与数值见预注册 `pilot_gate.g1`）：
- `passed`：可以 `run_all.sh main`。main/seeds 开始前用本机代码从四份 dev 评测的原始记录重算，与 `pilot_gate.json` 不一致即拒绝。
- `underpowered`（pre 侧条件不达标，训练开始之前就判定，先导不训练）或 `failed`：**停止并保留记录；其他做法须修订预注册（修订须用户签字）**。
  没有人工放行的入口：`R2_PILOT_ACCEPTED` 在 v6.2 下不起任何作用，非空即拒绝。failed 不可重跑。
- `invalid`（infra 回答的两种插补下判定不一致）：补救只有一种——**只对同一批已签名的回答重新判分**，不重新生成、不重新评测、不重新训练。
  `rl/v6/rejudge.py` 不调用模型，不需要 `OPENAI_*` 变量；**`R2_CACHE_DIR` 指向评测缓存**；要求当前代码、题目清单、平台与原评测相同。
```bash
R2_CACHE_DIR="$R2_EVAL_CACHE_DIR" python -m rl.v6.rejudge --source "$R2_EXPERIMENT_DIR/pilot-post-t1/dev" --eval-set rl/eval_sets_v6/dev.json [--workers N]
```
  写出 `<实验>/pilot-post-t1-rj1/dev`（`--out` 可不给；给了必须就是这个名字）。再判一级时 `--source` 给 `…-rj1/dev`，写出 `…-rj2/dev`；最多到 `rj3`。
  pre 一侧同理（`pre-hi-t1` → `pre-hi-t1-rj1`）。没有 infra 回答的目录、已经是 `rj3` 的目录、原口径（每题 1 答）的目录都会被拒绝。每个 infra 回答
  在一次运行里最多判 3 次。然后**原样重跑 `run_all.sh pilot`**：训练与两份评测都已完成，会被跳过（不起服务、不重新采样），只按重判后的目录重算
  `pilot_gate.json`。重判到 `rj3` 仍 invalid → 交人裁决。
- 链路保真检查不达标不是先导的结果（见 §5）。

## 9 训练中断的处置与披露（决策智能体 2026-12-17 裁决，**待用户确认**；预注册条文以 `rl/v6/PREREG_v6.json` 为准）
- 规则：训练中途因基础设施故障中断（进程崩溃、机器被停、磁盘或显存问题）时——中断发生在最近一次检查点保存完成之前 → 允许以同一配置、
  同一种子**从头重训**（先导只在第 50 步保存一次，所以先导期间的任何中断都是从头重训）；发生在某次保存之后 → 从该检查点**续跑**
  （主实验第 50、100 步）。**不得因训练奖励的走势而人为中止后重训。** 这与"G1 failed 不可重跑"和"链路检查不达标不许重新训练"是两回事：
  前者发生在任何 post 评测存在之前。
- 操作上仍是"原样重跑同一条命令"：从头重训还是续跑由 `rl/autodl/run_state.py` 按磁盘状态决定，不由操作者选；配置或种子变了
  （`run_config.json` 不同）launch 会拒绝在同一目录继续。
- **正式训练必须 `R2_KEEP_CKPTS=2`**（`R2_TASKSET=v6` 且不是冒烟；`run_condition.sh` 在 v6 下的缺省就是 2，显式设成 1 会被 `launch` 与 pipeline
  在启动前拒绝，`run_all.sh check` 也会报）。原因：`R2_KEEP_CKPTS=1` 在保存下一个检查点之前先删旧的，写新检查点的窗口内（约 1 分钟，未实测）
  崩溃就没有任何可续跑的检查点，只能从头重训——与上面"某次保存之后只许从该检查点续跑"的规则冲突，验收端会把这种从头重训判为违规。
  `2` 是先写新、核验、再删旧，第一次保存完成之后任何时刻崩溃都至少有一份完整的检查点。
  代价是磁盘：单个 150 步运行自身的峰值占用由 24.2 GB 变成 **42.4 GB**（两份检查点 36.4 + L3 编译缓存 4.0 + 三个 adapter 快照 1.6 +
  落盘/指标/账本/日志 0.4），启动前要求数据盘空闲 **50.4 GB**（再加 8 GB 余量；`disk.check` 按这个数预检，不足即拒绝）；运行结束 prune 之后只留 2.0 GB。
  每个正式训练运行启动前都按 50.4 GB 预检（先导只在结束时保存一次、实际只会有一份检查点，但预检不区分）。运行结束后留在盘上的：先导约 0.9 GB、
  每个 150 步运行 2.0 GB；全部评测输出合计约 0.6 GB（估算）。所以**从先导开始之前算起**，数据盘空闲至少要有：跑完先导与主实验四个条件约 **58 GB**
  （50.4 + 0.9 + 3 × 2.0 + 0.6，第 4 个条件启动时仍要有 50.4）；再跑完 seeds 阶段（按 `R2_EXTRA_SEEDS=43,44`、缺省的 C-hi / C-lo 计，共 4 个运行）约 **66 GB**
  （50.4 + 0.9 + 7 × 2.0 + 0.6；每多一个追加运行再加 2.0）。**空间不够就先清理旧产物，不得改成 1。** 这些数都是按源码估的上界（`python -m rl.autodl.disk --table`），
  检查点的实际大小看 `pruned.json` 的 `freed_bytes`；预检用的是预算表里的常数，实测更小也不会自动放宽。冒烟不受此限。
- 每一次启动都记入 `<运行目录>/launches.jsonl`（只追加）：
  | 行（`event`） | 内容 |
  |---|---|
  | `launch` | `time`、`state`（`fresh` 新开 / `restart` 从头重训 / `resume` 续跑）、`resume_from`（续跑的检查点步；从头为 null）、`total_steps`、`ledger`（启动时账本的概况，其中 `last_train_step` = 被中断的那一段完成到第几步） |
  | `restart_from_scratch` | 从头重训之前写：`time`、`reason`、`archived`（各残留目录改名后的名字）、删除的分片 |
  | `interrupted` | verl 非正常结束时写：`time`、`reason`、`returncode`、`ledger`。launch 进程自己被终止（机器被停、`kill -9`）时来不及写这一行，原因要看 `train.log` 末尾 |
  | `final_seal` | 训练结束：`time`、`step` |

  `python -m rl.autodl.run_state <运行目录>` 把它汇总成报告要的数：启动次数、从头重训次数、续跑次数、每一段会话是怎么结束的、
  中断时完成到第几步、原因与退出码。"中断时完成到第几步"也可以直接从账本读：两条会话边界（`kind` 为 `abort` / `resume` 的行）之间
  最后一条 `kind = seal` 且 `validation` 为假的行的 `step`。
- 被中断的那一段留下的东西都在运行目录里，不删：**奖励账本 `rewards.jsonl` 原地保留、接着追加**（下一段会话第一次写入时先写一条
  `abort` / `resume` 控制行作边界；旧行照计成本、不计有效结果）；`train.log`、`launches.jsonl` 同样只追加；从头重训时 `adapters/`、`rollouts/`、
  `validation/`、`metrics/` 改名为 `<名字>.stale-<UTC>/`，未被指向的检查点移入 `checkpoints.stale-<UTC>/`（FSDP 分片删除）；
  续跑时不改名，被重放的那些步的 `rollouts/<步>.jsonl`、`validation/<步>.jsonl` 会被新的同名文件覆盖（它们对应的奖励行仍在账本里），
  `metrics/` 每次启动一个新文件。正式回传收哪些 `*.stale-*` 由验收端决定（诊断副本带回 `rollouts/validation/metrics` 的留档，不带 adapter 与检查点的）。

## 10 诊断回传（阶段失败或冒烟时的 `collected/.../diagnostic`）
- 评测服务的密钥经 `--api-key` 传给 vLLM，vLLM 会把它打进启动日志的参数行。诊断副本里一律抹掉：当前环境里的密钥原文，加上
  `api_key` 字段、`--api-key` 选项与 `Bearer` 令牌的形态（换过密钥之前的旧日志也覆盖）；服务器上的原件不动。
- 任何位置的 `served.jsonl`（链路检查里服务端输出的 token id，可解码回回答文本）都不带回；`check.json`、`reference.json`、`history.jsonl` 带回。
- 评测台账（§14，在实验目录之外）整份带回成顶层的 `eval_journal.jsonl`，与正式回传包里的名字相同。

## 11 冒烟与彩排
v6.2 的冒烟阶段没有改：它仍会把冒烟 adapter 放到 15 道 dev 题上评一次（现在走运行时 LoRA）。起点模型已是 π_SFT，用正式密钥跑冒烟会在
正式 dev 题上留下接近 pre 的读数——所以**先导之前的冒烟与全尺寸彩排一律在测试密钥的独立部署里做**（计划审查 §G；零放行开关），
正式密钥的部署里不跑 smoke。第三轮（R3-4）起由代码把关：`R2_TASKSET=v6` 下 smoke 阶段一开始就算本机密钥的指纹
（`rl.v6.tasks.fingerprint()`，评测清单里 `key_fingerprint` 用的同一个函数；不是秘密），等于预注册登记的正式密钥指纹
（`settings.FORMAL_KEY_FINGERPRINT`）即拒绝，报"冒烟只在测试密钥的部署里做（见 README v6.2 修订）"；登记值还是空（草稿）时照常可跑。
只把关 `run_all.sh smoke`（`pipeline.smoke_stage`）；手工 `R2_SMOKE=1 bash rl/autodl/configs/run_condition.sh` 不经过这道检查，正式部署里不要这样做。

## 12 v6.2 只能在 AutoDL 上验证的项
- 运行时 LoRA 整链（pipeline → serve → `eval_model.sh` → `rl.v6.eval`），以及带 adapter 与不带 adapter 的服务参数在 vLLM 0.11.0 下的实际行为；
- 链路保真检查在真实模型上的一致率（正向、反向对照、起点模型底噪）、参考前向的设备选择与耗时、peft 的 `disable_adapter` 对照前向；
- 分布口径评测在全尺寸并发下的 infra 率与重发次数（600 秒超时是否够）；
- 训练 rollout 实际不截断（top_k=−1、top_p=1）的事实核对；
- 固定提示文件在正式密钥下的内容与摘要（每条提示的 token 数）。
- 第三轮：分歧位置的个数与两种情形下的一致比例（三个下限都要靠它们定）；评测台账在真实中断（OOM、掉电）下留下的记录是否够用；
  原始基座目录的内容摘要与登记值是否相同、原始基座在同一套服务参数下能否正常起服务。

## 13 第三轮补充（2026-12-17 晚；`SPEC_V62_R3.md`）：一览
| 项 | 内容 | 在哪里 | 是否改判据 |
|---|---|---|---|
| R3-1 | 链路保真检查加两条"分歧位置"判据，查出"adapter 没挂上" | §5、清单 §12.2 | 是，**待用户确认** |
| R3-2 | 评测台账：同一模型换实验目录重评、清掉结果重评都留痕 | §14 | 披露与核对规则，**待用户确认** |
| R3-3 | 原始 Qwen3-4B（SFT 之前）的评测入口，三种提示各评一次 test | §15 | 条文的解释，**待用户确认** |
| R3-4 | 冒烟不得在正式密钥的部署里跑 | §11 | 否（仅告知） |

## 14 评测台账（R3-2）
- 是什么：实验目录之外的只追加文件 `$R2_EVAL_JOURNAL`（缺省 `/root/autodl-tmp/r2-journal/eval_journal.jsonl`，目录不存在就建）。
  温度 1 的评测不可复现，同一个 adapter 换一个实验目录再评一次等于重掷；pre 评测同理。台账把每一遍评测的启动与收尾记在实验目录之外，
  验收端据此发现"同一份评测出现在不止一个实验目录""结果被清掉后重评"。**不要把它指到实验目录之内**（流水线会拒绝），
  也不要在两次正式运行之间删它或换路径；彩排用测试密钥，评测清单摘要不同，不会与正式评测混淆。
- 谁写：`pipeline.evaluate`（v6）每**实际启动一遍评测**——原口径一遍、分布口径一遍各算一次，因已完成而跳过的不记；链路保真检查、
  冒烟的同步正对照、`prepilot`、`rejudge` 都不是正式评测，不记。评测入口处先把文件建好，所以正式阶段只要调用过评测它就存在。
- 记什么（每行一个 JSON 对象）：
  | `event` | 何时 | 除标识字段外的键 |
  |---|---|---|
  | `eval_start` | 一遍评测启动之前 | `splits`（本遍要评的）、`rows_before`（各 split 启动前已落盘的行数）、`resumed`（= `rows_before > 0`） |
  | `eval_done` | 一遍结束时，每个已完整的 split 一行 | `splits = [该 split]`、`rows`（总行数） |
  | `eval_abort` | 一遍结束时，每个仍不完整的 split 一行 | `splits = [该 split]`、`rows`（当时已落盘的行数）、`exit_code`（评测脚本的退出码；不是脚本非零退出造成的中止为 null） |

  标识字段：`time`（UTC）、`experiment`（实验目录的真实路径）、`name`（评测目录名，分布口径带 `-t1`）、`mode`（`legacy` 原口径 / `dist` 分布口径）、
  评测身份的 `stage` / `condition` / `training_seed`、`base_sha256`、`adapter_sha256`（无则 null）、`eval_set_sha256`（`{split: 评测清单文件
  rl/eval_sets_v6/<split>.json 的 sha256}`）、`prereg_sha256`、`run_id`。行数数的是 `<评测目录>/<split>/samples.jsonl`。
- 局限：流水线进程自己被直接杀掉（掉电、`kill -9`）时来不及写收尾行，下一次启动的 `rows_before` 会如实反映当时已有多少行；
  台账没有签名，持有服务器写权限的人可以删改——它防的是差错与事后说不清，不防蓄意伪造。
- 回传：正式收集把整份台账带回成包里顶层的 `eval_journal.jsonl`（文件里可能有别的实验的行，全部带回）；诊断副本也带。
- 查看：`python -c "from rl.autodl import pipeline as P; [print(r['time'], r['event'], r['name'], r['splits'], r.get('rows', r.get('rows_before')), r['experiment']) for r in P.read_journal()]"`。

## 15 原始基座的评测（R3-3）
- 是什么：v6 条文里"基座在 hi/lo/mf 三种提示下各评一次"在 v6.2 下由起点模型 π_SFT 承接（pre-* 评测）；另把原始
  Qwen3-4B-Instruct-2507（SFT 之前）在三种提示下各评一次 test，作为必报的背景项，说明 SFT 热启动本身贡献了多少。不参与任何检验。
- 怎么跑：主实验阶段在 pre-* 之后由流水线自动评 `raw-hi`、`raw-lo`、`raw-mf`（只 test、只原口径）。操作者要做的只有一件：
  环境文件里加 `export R2_RAW_BASE_PATH=<原始 Qwen3-4B-Instruct-2507 的目录>`（实体目录，不含符号链接；内容摘要必须等于预注册登记的
  `settings.RAW_BASE_SHA256`）。未设置或目录不存在，在起服务之前报错。
- 流水线一侧的行为：服务按 `R2_RAW_BASE_PATH` 起（同一套服务参数，不挂 adapter）；评测身份的阶段是 `raw`、条件 `base`、无 adapter、
  基座摘要 = 该目录的内容摘要；不做链路保真检查；不评分布口径（给了 `dist` 或 adapter 即报错）。
- 手工评测（§4 的写法）：`R2_EVAL_MODEL_PATH` 指向原始基座目录起服务，`R2_EVAL_STAGE=raw-hi`（或 lo / mf）、`R2_EVAL_VARIANT` 与之相同、
  `R2_BASE_SHA256` 取原始基座目录的内容摘要、不设 `R2_ADAPTER_SHA256`、`R2_EVAL_K=1`、`R2_EVAL_TEMPERATURE=0`。

## 16 验收报告里与本包有关的字段（`rl/v6/collect.py` 的 verify 写出；字段含义以验收端代码为准）
- `runs.<运行>.launches`：`run_state.launch_summary` 的汇总（§9）——`starts` 启动次数、`fresh`、`restart_from_scratch` 从头重训次数、`resume`
  续跑次数、`interruptions`、`sessions`（每段的 `state`、`resume_from`、`ended` 结束方式、`completed_step` 完成到第几步、`reason`、`returncode`）、
  `final_seal_step`。
- `runs.<运行>.ledger_sessions`：账本按会话切分的概况（会话边界是 `abort` / `resume` 控制行）——每段的 `first_step`、`last_sealed_step`、
  `sealed_steps`、`records`、`closed_by`（`abort` 尾部留有未封印的记录 / `resume` 尾部已封印 / `final_seal` 正常结束 / null 账本到此为止）。
  它与 `launches` 互相核对，对不上或违反训练中断规则即拒绝。
- `runs.<运行>.stale`：随包带回的、被中断会话的留档目录名（从头重训时改名成 `<名字>.stale-<UTC>` 的 `rollouts` / `validation` / `metrics`）。
- `chain_checks.<评测目录名>`：该评测的链路保真检查——`positions` / `agree` / `rate` / `min_rate` 与 `effect_positions` / `effect_agree` /
  `effect_rate` / `effect_min_rate` / `effect_min_positions`（三条判据用的数）；`runs`（history 的行数 = 起服务做检查的次数）、`checks`
  （有判定的次数）、`below`（其中不达标的）、`no_verdict`（走到 check 但输入对不上或无法判定的，退出码 2）、`crashed`（`collect` / `reference`
  子进程失败、没走到判定的）；`warnings`（check.json 里只报告的提示，原样带出）；`adapter_effect`（分歧位置上服务端输出与带 adapter 的 /
  与起点模型的 / 与两者都不同的个数，原样带出）。
- `eval_journal`：评测台账的核对结果——`rows` 台账总行数、`relevant` 本包相关的行数、`experiments`、`resumed_starts`、`aborts`、
  `fresh_starts_after_abnormal_end`（前一遍没有正常结束之后的全新启动，不拒绝但单列）、`relevant_rows`。
- `key`：评测清单里的密钥指纹与是否等于登记的正式指纹（只披露）；`raw_base`：原始基座三种提示的成功率（背景项）。

