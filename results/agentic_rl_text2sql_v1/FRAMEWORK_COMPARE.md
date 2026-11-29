# slime 与 verl 对比（调研智能体，2026-11-26）

> **诚实边界（必读）**：本次只用 slime 做过上机实测（2×RTX PRO 6000 Blackwell，非 docker 安装，ReTool SFT+RL、多轮 Text-to-SQL 三组对照）。**verl 没有在同一硬件上跑过任何任务**，下文关于 verl 的判断全部来自它当前代码（commit 64aef647，2026-11-26）和文档，**不是实测对比**。没有编造任何 verl 的吞吐数字。
>
> 证据标注：【实测】=本次 slime 实验（注明文件）；【读代码】=仓库内文件/函数；【文档】=仓库内文档或网页 URL；【未核实】=没有找到当前依据或无法在云端验证。
> 版本：slime `THUDM/slime@79aa41a8`（2026-11-06；2026-11-26 用 `git ls-remote` 确认它仍是 main 的 HEAD）；verl `volcengine/verl`（已迁到 `verl-project/verl`）`@64aef647`（2026-11-26 19:18 +0800，`verl/version/version` = 0.10.0.dev；PyPI 最新正式版 0.9.1）。verl 的 `recipe/` 是子模块（verl-recipe），没有克隆，DAPO/GSPO 等 recipe 只按 README 记述。

## 结论摘要
1. 两者都是"Ray 调度 + 训练引擎 + SGLang/vLLM 推理 + 权重同步"的 RL 后训练框架：**slime** 小而直，Megatron 唯一训练后端、SGLang 原生，"自定义生成函数 + 奖励钩子"就是全部扩展面；**verl** 大而全，FSDP/FSDP2/Megatron 等多种后端 × vLLM/SGLang/TRT-LLM，算法与样例多得多，配置走 Hydra。
2. 对我们这次的"三组奖励 + 按轮信用分配"：slime **不改源码**就做成了（每轮拆成一个样本 + 奖励后处理钩子），代价是训练 token 约翻倍【实测】；verl 的数据通路本来就是逐 token 奖励张量，按轮回报更自然，但要做到"每轮奖励落到 token 上"，需要覆盖或修补约 10 行内部代码，再注册一个约 30 行的优势函数【读代码，未运行】。
3. verl 的优势在于：LoRA、FSDP（HF 模型直接训）、算法种类多、社区大约是 slime 的 3 倍、文档和样例多；slime 的优势在于：代码路径短、贴近 Megatron（与预训练同栈）、agent 接口简洁，背后有 GLM 系列生产训练（依据是 README 的自述）。
4. 对这位用户（个人、2–4 张卡、做 agentic RL 研究和练手，同时想掌握预训练）的建议：**当前项目继续用 slime**；再补一次 **verl 的小规模复现**（FSDP + 同一个 SQL 任务），既能把两者的结论变成实测，也能学到 FSDP/LoRA 那条技术路线。理由和不确定之处见第 5 节。

---

## 1. 总对比表

| 维度 | slime（79aa41a8） | verl（64aef647） | 证据 |
|---|---|---|---|
| 发起方/定位 | 清华 THUDM/智谱；"SGLang 原生、面向 RL scaling"；README 称是 GLM-4.5…GLM-5.3 的 RL 框架 | 字节 Seed 发起、社区维护（2026-01 迁到 verl-project）；HybridFlow 论文开源版；面向通用 RLHF/RLVR/agentic | 【文档】两仓库 README |
| 编排 | Ray；训练（Megatron）/ 推理（SGLang + router）/ Data Buffer 三块 | Ray single-controller；V1 trainer + TransferQueue + AgentLoop + RewardLoop | 【读代码】`slime/ray/`、`verl/trainer/ppo/v1/trainer_base.py` |
| 同步/异步 | 默认同步；`--colocate` 训推同卡；全异步走 `--rollout-function-path …fully_async_rollout`，要求训推分卡 | `trainer.v1.trainer_mode` = `sync` / `colocate_async` / `separate_async`（后两者带 partial rollout 和陈旧度控制） | 【读代码】`slime/utils/arguments.py`、`docs/en/advanced/rl-systems.md`；`verl/trainer/ppo/v1/trainer_{sync,colocate_async,separate_async}.py`、`docs/advance/v1_async_trainer.md` |
| 训练后端 | **只有 Megatron**（`--train-backend` choices=["megatron"]；FSDP 在 v0.2.3 移除） | FSDP、FSDP2、Megatron（经 Megatron-Bridge），另有 VeOmni、TorchTitan、Automodel 引擎 | 【读代码】slime `arguments.py:1730`；【文档】https://github.com/THUDM/slime/releases ；【读代码】`verl/workers/engine/` |
| LoRA | **无**（全仓库只有 MLA 的 q/kv_lora_rank；README 说下游 Miles 提供了 LoRA） | FSDP 与 Megatron 都支持 LoRA（`model.lora_rank`、`model.lora.*`，`examples/tuning/lora/`） | 【读代码】grep；verl `docs/advance/ppo_lora.rst` |
| 模型接入 | HF→Megatron 有加载器的 model_type（qwen2/3、qwen3_5、llama、glm4、deepseek_v3、kimi_k2 等 20 种）可直接加载 HF；样例流程是先转成 torch_dist（我们转 4B 用了 20 s）；新架构要写 Megatron spec + 权重映射 | FSDP 直接用 HF transformers 模型；Megatron 默认走 Megatron-Bridge 直接读 HF，不需要 dist 中间格式 | 【读代码】slime `hf_to_megatron/__init__.py:_LOADERS`、`checkpoint.py:load_checkpoint`；【实测】`work/train/NOTES.md`；【读代码】verl `use_mbridge: true`；【文档】v0.9.0 发布说明 |
| 推理后端 | SGLang（打补丁版本，`--sglang-*` 透传）；下游 vime 换成 vLLM | vLLM（≥0.18）、SGLang、TRT-LLM、HF | 【读代码】verl `verl/workers/rollout/`；【文档】`docs/start/install.rst` |
| 训推共卡与权重同步 | colocate 用 CUDA IPC，分卡用 NCCL 或磁盘（支持 delta）；torch_memory_saver 负责 offload | hybrid engine：sleep/wake；checkpoint_engine 后端有 naive/nccl/nixl/mooncake/delta 等 | 【文档】slime `rl-systems.md`；【读代码】`arguments.py --update-weight-*`；verl `verl/checkpoint_engine/` |
| 内置算法 | 优势估计：grpo、gspo、cispo、reinforce_plus_plus(_baseline)、ppo(critic)；DAPO 的部件（`--eps-clip-high`、动态采样过滤）；KL（k1/k2/k3/low_var_kl，loss 或 reward 两种用法）、熵项；Dr.GRPO 开关；TIS / 自定义 MIS / OPSM / 路由回放；OPD | 优势估计：gae、grpo、rloo、reinforce++(_baseline)、remax、opo、gpg、grpo_passk、gdpo、optimal_token_baseline 等；策略损失：vanilla、gspo、sapo、cispo、clip_cov、kl_cov、dppo、dro 等；DAPO（clip_ratio_high、filter_groups、超长惩罚）；KL loss / KL in reward（固定或自适应）；rollout_correction（token/序列 IS、IcePop、拒绝采样、bypass） | 【读代码】slime `arguments.py:1030-1260`；verl `core_algos.py`、`config/algorithm/rollout_correction.yaml` |
| 多轮 / 工具 | `--custom-generate-function-path`：自己写 async 函数，直接对 SGLang `/generate` 发 token id，自己维护 `loss_mask`，可返回 `list[Sample]`（拆段/子智能体）；`slime/agent` 里有 OpenAI/Anthropic 协议适配器 | AgentLoop：继承 `AgentLoopBase.run()` 返回 `AgentLoopOutput(prompt_ids, response_ids, response_mask…)`；有现成 `ToolAgentLoop` + `BaseTool`/`@function_tool` + 工具 YAML；多轮分词一致性默认严格检查 | 【实测】`work/sqlrl/DESIGN.md §2`；【读代码】verl `experimental/agent_loop/*.py`、`verl/tools/`；【文档】https://verl.readthedocs.io/en/latest/sglang_multiturn/multiturn.html |
| 按轮信用分配 | 不改源码可以做：每轮一个样本 + `--custom-reward-post-process-path`（已上线）；代价是训练 token 约翻倍 | 逐 token 奖励张量 + 可注册的优势函数，天然能表达；但当前代码把标量奖励只放在最后一个 token，要改约 10 行或覆盖 `as_dict` | 【实测】DESIGN.md §1、sqlrl/NOTES.md；【读代码】见 §3.6 |
| 沙箱 / 多智能体 | 沙箱由用户自己实现（我们的 SQLite 只读沙箱；`coding_agent_rl` 样例）；`examples/multi_agent` | 有 Sandbox Fusion 集成配置；多智能体主要靠下游项目（Dr. MAS、uni-agent），核心库里不是一等功能 | 【读代码】verl `sandbox_fusion` 配置；【文档】README |
| 数据 / 评测 | jsonl 等 + `--input-key/--label-key/--metadata-key`；`--eval-interval` + `--eval-config` 支持多个评测集（我们用过） | parquet（`prompt/data_source/reward_model/extra_info`），可自定义 Dataset；`test_freq`、`val_before_train`，指标按 data_source 分开 | 【实测】`work/train/NOTES.md`；【文档】verl `docs/preparation/prepare_data.rst` |
| 检查点 | Megatron torch_dist；`--no-save-optim` 只存模型（4B 7.6 G）；`--save-hf`；续训时步数连续 | `save_contents` 可任选 model/optimizer/extra/hf_model；`resume_mode: auto`；`max_actor_ckpt_to_keep` | 【实测】train/NOTES.md；【文档】verl `docs/advance/checkpoint.rst` |
| 可观测性 | wandb / tensorboard；`--custom-rollout-log-function-path`；`--save-debug-rollout-data`（与只存模型冲突） | console/wandb/swanlab/mlflow/tensorboard；`rollout_data_dir` 按步写 jsonl；rollout trace（mlflow 等）；RL-Insight | 【实测】；【读代码】verl config `trainer.logger`、`trainer_base.py:_dump_generations` |
| 安装 | 官方推荐 docker（cu130 镜像）；有 `build_conda.sh`；版本钉得很死，并给 SGLang/Megatron 打补丁；sm_120 要自己补架构 | uv 锁文件 + 预编译轮子仓库（cu130 / torch 2.13），也有 docker；CUDA ≥ 12.8；sm_120 x86 轮子是否覆盖【未核实】 | 【实测】`work/env/*`；【文档】verl `docs/start/install.rst`、`pyproject.toml` |
| 社区（2026-11-26） | 约 8.3–8.5k star；git 作者邮箱 198 个、提交 1,669 个；近 3 个月 50 个提交、15 位作者；最新 tag v0.4.0（GitHub Releases 页面最新仍显示 v0.3.2，日期 08-28） | 约 23.9k star；作者邮箱 808 个、提交 3,271 个；近 3 个月 337 个提交、113 位作者；PyPI 0.9.1（2026-09-20） | 【文档】GitHub/ossinsight/PyPI 页面；【读代码】treeless clone 的 git log 统计 |

---

## 2. 定位与总体架构

- **slime**【文档】README：两条核心能力，一是用 Megatron 加 SGLang 做高性能训练，二是用自定义接口做任意数据生成；三模块是 training (Megatron) / rollout (SGLang + router) / Data Buffer。README 称它是 GLM-4.5 到 GLM-5.3 的 RL 框架。下游生态有 Miles（RadixArk）、vime（vLLM 项目，把推理换成 vLLM）、Dressage、Relax 等。参数分三类：Megatron 参数原样透传，SGLang 参数加 `--sglang-` 前缀，再加 slime 自己的参数。这对想学 Megatron 的人很直接。
- **verl**【文档】README：HybridFlow（EuroSys'25）的开源实现，"hybrid-controller" 编程模型，强调能灵活组合后端、灵活映射设备。2026-11 起主线只保留 V1 trainer（V0 已删），fully-async/one-step-off 移到了 verl-recipe。V1 训练循环建在 TransferQueue（KV 化的批数据）、AgentLoopManager、RewardLoopManager、CheckpointEngineManager 之上【读代码】`verl/trainer/ppo/v1/trainer_base.py`。
- **同步与异步**：slime 的 `train.py` 是"生成 → 训练 → 同步权重"的串行循环；colocate 时训推交替占卡。全异步要换 rollout 函数并分卡，文档提醒要看 `staleness/*`【文档】`docs/en/advanced/rl-systems.md`。verl 的三种模式里，`colocate_async` 在共卡情况下也能做 partial rollout 加预热批【读代码】`trainer_colocate_async.py`。**在 2 张卡上，verl 有一条 slime 没有的"共卡异步"路径**；它能带来多少收益【未核实】。
- 【实测】我们的 colocate 同步模式下，每步有约 12–18 s 固定开销（训推切换加权重同步，4B 模型），在 40–120 s 一步里占的比例不小（`work/sqlrl/NOTES.md` 带卡检查第 5 节、ARL_BRIEF §16）。

## 3. 分维度展开

### 3.1 训练后端、并行、LoRA、模型接入
- slime 只有 Megatron，TP/PP/CP/EP、CPU 卸载 Adam、动态 batch 都走 Megatron 参数【读代码】。没有 LoRA【读代码】。新架构要写 Megatron `ModuleSpec` 和权重映射，例如 Qwen3-Next 的 GDN 层【文档】`docs/en/advanced/arch-support-beyond-megatron.md`。
- 【实测】4B 稠密模型在 2 卡上用 TP1 DP2、全量重算、`--optimizer-cpu-offload`：SFT 每卡约 54 GB；RL（colocate、SGLang 显存 0.6–0.7）峰值 74–84 GB，出现过一次 95.1 GB。CPU 卸载后 Adam 在 CPU 上算，每次更新 5–7 s，CPU 占用约 1550%×2（ARL_BRIEF §15）。
- verl 推荐用 FSDP/FSDP2 做研究原型，用 Megatron 追求扩展性【文档】`docs/start/install.rst`。FSDP 直接加载 HF 模型，默认注意力实现是 `flash_attention_2`（可用 override_config 改）【读代码】`verl/workers/config/model.py:185`。LoRA 在 FSDP 与 Megatron 下都有【文档】`docs/advance/ppo_lora.rst`。
- 检查点格式：slime 也能直接加载已支持 model_type 的 HF 目录（`checkpoint.py` 对非 Megatron 目录走 `_load_checkpoint_hf`）【读代码】，但存盘是 torch_dist，转 HF 要另外的工具。我们的评估智能体发现 slime 自带转换工具因为缺 common.pt 用不了，只好自写薄包装 `dist2hf.py`【实测】ARL_BRIEF §17。verl 可以直接把 `hf_model` 写进 `save_contents`【文档】`docs/advance/checkpoint.rst`。

### 3.2 推理后端、共卡、权重同步、显存
- slime：SGLang（我们用的是 0.5.21 加 7 个补丁）。colocate 时通过 torch_memory_saver 把训练端卸到 CPU，权重走 CUDA IPC。分卡时用 NCCL 或磁盘，可做 delta 同步【读代码/文档】。
- verl：vLLM / SGLang（pyproject 钉 sglang 0.5.20、vllm 0.34.0）/ TRT-LLM / HF。共卡用 sleep/wake 释放 KV 和权重【读代码】`trainer_sync.py`。checkpoint_engine 有多种传输后端，v0.9.0 新增了 delta_sharded【文档】https://newreleases.io/project/github/verl-project/verl/release/v0.9.0 。
- 【实测】slime 在 sm_120 上：SGLang 自动选 flashinfer；Megatron 的 `--attention-backend flash` 不可用，要改成 auto 或 fused；还必须设 `SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python`，否则运行时会 JIT 编译 Rust 并卡住（`work/env/NOTES.md` 13:45–13:52）。

### 3.3 算法与损失
- 两者都内置 GRPO、Dr.GRPO（不除标准差）、REINFORCE++、PPO+critic、GSPO、CISPO、DAPO 各部件、KL（loss 内或 reward 内）、熵正则和 TIS 类 off-policy 修正【读代码】（文件见总表）。
- verl 独有或更全的：RLOO、ReMax、OPO、GPG、GDPO、pass@k GRPO、最优 token 基线（含多轮工具场景的 TIR 版本）、clip/kl-cov、SAPO、DPPO、DRO，以及 rollout_correction 一整套（IS/RS/bypass），另有 PF-PPO、PRIME 等 recipe【读代码】`core_algos.py`。
- slime 独有或更突出的：`--use-opsm`、R3 路由回放（MoE）、`--custom-tis-function-path`、`--custom-pg-loss-reducer-function-path`、OPD 可以叠加在任意估计器上【读代码】`arguments.py`。
- 扩展方式：slime 给的是函数路径参数（`--custom-advantage-function-path`、`--custom-loss-function-path`、`--custom-reward-post-process-path` 等）；verl 用注册器（`register_adv_est`、`register_policy_loss`），外部模块可通过环境变量 `VERL_USE_EXTERNAL_MODULES` 在每个进程里 import 进来【读代码】`verl/__init__.py`。
- 损失归约：slime 默认对每条 rollout 取 token 平均，再在 rollout 之间平均【实测/读代码】DESIGN §1.1。verl 有 `token-mean`（默认）、`seq-mean-token-mean`、`seq-mean-token-sum(-norm)`、`token-sum`，要对齐 slime 用 `seq-mean-token-mean`【读代码】`core_algos.py:agg_loss`。

### 3.4 Agentic / 多轮 / 工具调用
- **slime 的形态**：自定义 `async generate(args, sample, sampling_params, evaluation=False) -> Sample | list[Sample]`。自己把 token id 直接发给 SGLang `/generate`，工具返回拼回去时 `loss_mask=0`、logprob 记 0；返回 list 时同一 `rollout_id` 的兄弟样本会落在同一训练步，损失按整条 rollout 归一【读代码+实测】DESIGN §1.1、§2.4。我们实测：整条轨迹解码结果与 Qwen3 官方模板渲染 105/105 逐字符一致，停止 token 151645 在 logprob 里会被训练到（`work/sqlrl/NOTES.md`）。官方说明这是推荐的 agent 接入方式，另有 OpenAI/Anthropic 协议适配器，可以接黑盒 agent【文档】`docs/en/get_started/agent.md`。
- **verl 的形态**：`AgentLoopBase.run()` 通过 `LLMServerClient.generate` 拿 token；输出带 `response_mask`（1=模型 token，0=工具 token）。用 `@register("name")` 注册，数据里的 `agent_name` 字段决定每条样本用哪个 loop。现成的 `ToolAgentLoop` 处理 hermes 格式的工具调用、并行调用数、工具返回截断，并记录 `turn_scores`/`tool_rewards`（**但这两个字段不参与优势计算**，只作为 extra_fields 透传）【读代码】`tool_agent_loop.py`、`agent_loop.py:1244`。多轮分词有 sanity check（默认 strict）【文档】https://verl.readthedocs.io/en/latest/sglang_multiturn/multiturn.html 。V1 的 TQ 路径允许 `run()` 返回 `list[AgentLoopOutput]`【读代码】`verl/trainer/ppo/v1/agent_loop_tq.py`。但官网 Agent Loop 页面（最后更新 2025-07-17）仍写"一条 prompt 一条轨迹"，文档落后于代码【文档】https://verl.readthedocs.io/en/latest/advance/agent_loop.html 。
- 观感【读代码，主观】：slime 的接口更"薄"，一个 async 函数就是全部，适合想自己掌握每个 token 的人；verl 给的脚手架更多（工具注册、模板合并、分词检查、trace），但要先理解 AgentLoopWorker / TransferQueue / Hydra 配置。

### 3.5 奖励与信用分配：三组奖励 + 按轮信用分配
**slime（已实现，未改 slime 源码）**【实测+读代码】`work/sqlrl/DESIGN.md`：
1. `--custom-generate-function-path generate_sql.generate`：多轮 SQL 交互，训练时把一条轨迹拆成 K 个 Sample（第 k 个 = prompt 加前 k 轮作为上下文，response 只含第 k 轮模型 token），共享 `rollout_id`/`group_index`。
2. `--custom-rm-path rewards.reward_sql`：同时算 A/B/C 三组奖励，返回 dict（score、各轮回报 G_t 等）。
3. `--custom-reward-post-process-path rewards.reward_post_process`：完全替换默认的 GRPO 归一化，给每个片段各自的优势 A_{i,t} = G_{i,t} − 组均值。训练端用原生 GRPO 把这个标量广播到片段的 token 上。
4. `--custom-rollout-log-function-path`：按轨迹记录 `sqlrl/*` 指标，因为 slime 自带的 `rollout/raw_reward` 按片段平均，有偏。
- 代价【实测】：训练 token 约为不拆分的 2 倍（冒烟每条轨迹约 1.8k 对 0.9k）；正式训练每步 256 条轨迹拆成约 520–550 个片段、45–95 万训练 token。三组都拆是为了让计算量一致。备选方案 T（借 `teacher_log_probs` 通道传逐 token 优势）和 U（约 15–20 行补丁加一个 token_advantages 字段）可以避免翻倍，但没有用。
- 限制【读代码】：slime 送到训练端的字段是固定白名单，没有逐 token 奖励字段；拆样本方案和 `--partial-rollout`、score centering、top-p<1 回放不兼容（我们在生成函数里断言拦截）。

**verl（应当怎么做；读代码推断，未运行）**：
1. 写一个自定义 AgentLoop（可参照 `ToolAgentLoop`，或者在 loop 里直接执行 SQL），用 `@register("sql_agent")` 注册，通过 `VERL_USE_EXTERNAL_MODULES=<我们的包>` 让驱动进程和各 worker 都 import 进来；数据加 `agent_name` 字段。loop 内记录每轮模型 token 在 response 里的区间。
2. **A、B 两组**：在 loop 里直接算好标量 R，写进 `AgentLoopOutput.reward_score`。这样 `_compute_score` 会跳过 RewardLoop（`agent_loop.py:_compute_score` 只在 reward_score 为 None 时才算），也可以改用 `reward.custom_reward_function`。配置 `algorithm.adv_estimator=grpo`、`norm_adv_by_std_in_grpo=False`（对应我们的只减均值）、`loss_agg_mode=seq-mean-token-mean`、`use_kl_in_reward=False`。**不需要改 verl。**
3. **C 组（按轮）** 有两处要动：
   - (a) 让每轮奖励 r_t 落到该轮最后一个模型 token 上。当前代码只把标量放在最后一个 response token：`AgentLoopOutput.as_dict()`（`agent_loop.py` 第 143–148 行的 `rm_scores[-1] = reward_score`），非 TQ 路径的 `_postprocess`，以及 `RewardManagerBase.assemble_rm_scores`。做法是约 10 行补丁，或者在自定义 loop 里返回一个覆盖了 `as_dict` 的 `AgentLoopOutput` 子类（不改源码，但依赖内部方法）。
   - (b) 用 `register_adv_est("grpo_turn")` 注册优势函数（约 30 行）：对 `token_level_rewards` 沿 token 反向累加，跳过 mask=0 的工具 token（与 `compute_reinforce_plus_plus_outcome_advantage` 现有写法一致），得到每个 token 的 G_t；减去同一 `uid` 组内轨迹总回报的均值，再乘 `response_mask`。`trainer_utils.compute_advantage` 的通用分支会传入 `token_level_rewards`、`response_mask`、`index`，够用；V1 的 `compute_advantage_for_multi_trajectories` 对非 GRPO 名字原样委托【读代码】。
   - **另一条路（不推荐）**：模仿 slime 拆样本，`run()` 返回 `list[AgentLoopOutput]`。但当前 `agent_loop_tq.py` 会把前面各段的 `reward_score` 统一覆盖成最后一段的值，GRPO 分支也会把最后一段的优势广播给所有段（`v1/utils.py`），所以不改代码做不到按轮。
   - 难度评估：中等。一个自定义模块，加约 10 行覆盖或补丁，加约 30 行优势函数，不会有训练 token 翻倍的开销。风险在于依赖的是快速变化的内部接口：V1 是 2026-11 才成为唯一主线，字段名可能变；还有 verl 默认的分词 sanity check 和 Qwen3 模板的对齐要实际跑过才知道。**以上都没有运行验证。**
- 小结：表达能力上，verl 的逐 token 奖励张量更贴合"过程奖励/按轮回报"；在**不改框架**这个约束下，slime 的公开钩子已经足够，而且我们已经验证过数值（97 个测试 + 三组冒烟）。

### 3.6 数据与评测
- slime：`--prompt-data` jsonl，配合 `--input-key/--label-key/--metadata-key`，metadata 原样挂进 Sample；训练中评测用 `--eval-interval`，多评测集用 `--eval-config`（YAML）。我们同时评了 val 696 题和 dev 1,034 题，每 10 步一次【实测】`work/train/NOTES.md`。
- verl：parquet，约定 `data_source / prompt（chat 列表）/ reward_model.ground_truth / extra_info`【文档】`docs/preparation/prepare_data.rst`；`val_files` 可以给多个，指标按 data_source 拆开；`val_before_train`、`test_freq`【读代码】配置。

### 3.7 检查点、续训、容错
- slime【实测】：`--no-save-optim --no-save-rng` 时每个检查点 7.6 G（4B）；从 iter 9 续训后步数连续，但优化器状态重建了。`--save-debug-rollout-data` 会打开训练容错模式，强制要求存优化器和 RNG，与只存模型冲突（`work/train/NOTES.md` 问题 2）。官方有 fault-tolerance、reproducibility 文档，SGLang 引擎有健康检查和自动恢复【文档】`arguments.py add_fault_tolerance_arguments`。
- verl【文档】：`save_contents` / `load_contents` 可以独立选，`resume_mode: auto`，有 `max_actor_ckpt_to_keep`；Megatron 下要写 `hf_model` 需要 Megatron-Bridge。只存模型时续训行为【未核实】。

### 3.8 日志与可观测性
- slime：wandb / tensorboard（我们只用 tensorboard）；自定义 rollout 日志函数；轨迹落盘要么用 debug dump（与只存模型冲突），要么自己在奖励钩子里写 jsonl（我们就是这么做的）【实测】。
- verl：`trainer.logger` 支持 console/wandb/swanlab/mlflow/tensorboard；`rollout_data_dir`、`validation_data_dir` 按步写 jsonl；rollout trace（mlflow 等）；另有 RL-Insight 项目【读代码/文档】。**这一项 verl 开箱更完整。**

### 3.9 安装与环境、上手、文档、样例
- slime【实测】：官方首推 docker 镜像 `slimerl/slime:latest-cu130`【文档】`docs/en/get_started/quick_start.md`。AutoDL 没有 docker，我们走 `build_conda.sh` 的改写版，遇到的问题：
  - 默认架构列表没有 sm_120，要自己加 12.0；
  - sglang 钉了一个只有 NVIDIA 存根 sdist 的 `cuda-tile`，要绕开；
  - SGLang 的 Rust 扩展离线编译缺 crate，要限定扩展范围；
  - nvidia-resiliency-ext 0.7.0 没有适合 Ubuntu 22.04 的轮子，只能源码构建；
  - apex 的检查顺序有问题；
  - 运行时还要补两个环境变量。

  加上之前无卡阶段预下载 4.5 G 轮子，有卡阶段安装约 31 分钟（`work/env/NOTES.md`）。版本钉得很死：torch 2.13 cu130、sglang 0.5.21 加 7 个补丁、Megatron ae76c60e 加 2 个补丁。样例脚本也有坑：31 个脚本开头有 `pkill -9 python` / `ray stop --force`（会杀掉 JupyterLab）；ReTool 样例用 `--attention-backend flash`，在 sm_120 上不可用；ReTool 样例的 prompt 会被套两层聊天模板，SFT 和 RL 用的模板也不一致【实测+读代码】。
- verl【文档】：以 uv + `uv.lock` 为主，原生组件（apex/TE/flash-attn/deep-ep）从 verl 自己的 wheelhouse 拉预编译轮子（cu130 / torch 2.13 / py3.12），megatron-core 从 git 构建；也提供 docker 镜像。要求 CUDA ≥ 12.8。**风险**：x86_64 轮子是否带 sm_120 没有找到明确依据（文档只写了 aarch64 是 "9.0;10.0"），FSDP 默认 FA2 在 sm_120 上是否可用【未核实】。在 AutoDL 上需要能访问 github.io 和 PyPI（我们实测 GitHub 要开加速，速度波动很大）。文档有自相矛盾和落后的地方：install.rst 一处写支持 Megatron-LM v0.13.1，同一页又写 megatron-core 钉在 core_v0.19.2；agentic_rl.rst（2025-07）引用的 `examples/sglang_multiturn/` 在当前仓库已经不存在【读代码】。
- 样例覆盖：verl 的 `examples/` 有约 30 个算法目录，另有 verl-recipe 仓库；slime 有 13 个样例（retool、search-r1、multi_agent、fully_async、coding_agent_rl、tau-bench、geo3k VLM 等）【读代码】。

### 3.10 性能与扩展性
- slime【实测，2×RTX PRO 6000，Qwen3-4B】：
  - SFT：28 s/步，约 1.07 万 token/s（两卡合计，slime 统计约 137–141 TFLOPS）；
  - ReTool RL：250–300 s/步，其中生成 180–330 s，约 0.6–1.1k token/s/卡，长尾明显；
  - SQL RL：训练端约 1.3–1.4 万 token/s，单步 73–119 s，轨迹变长后变慢；每步约 12–18 s 固定的切换和同步开销。

  来源：`work/train/NOTES.md`、`work/sqlrl/NOTES.md`、ARL_BRIEF §15–17。
- 公开的大规模案例：slime 有 GLM 系列（README 自述）；verl 有 DeepSeek-671B / Qwen3-235B（README，2025-06）、Mind Lab 64×H800 上万亿参数 LoRA GRPO（README，2025-12），以及 Seed-Thinking、DAPO 等。**没有找到两者在同一任务、同一硬件上的公开对比，本文不给相对快慢的结论。**

### 3.11 社区与成熟度（取数日期 2026-11-26）
- slime：GitHub 页面约 8.3k star（Releases 页显示 8.5k，快照不同）。git 统计：1,669 个提交、198 个作者邮箱（同一人可能有多个邮箱，只是近似）；2026-08-27 以来 50 个提交、15 位作者；2026-11 只有 4 个提交，main 最后一次提交在 11-06。Releases 页 v0.3.0（05-31）说"向 agent-first RL 迈进"，v0.3.2（08-28）加了官方 CUDA 13 / Blackwell 环境；仓库里有 v0.4.0 tag，但 Releases 页没有对应说明。下游项目多（Miles、vime、Relax、Dressage、OpenClaw-RL、P1、RLVE 等）【文档】https://github.com/THUDM/slime 、https://github.com/THUDM/slime/releases 。
- verl：ossinsight 显示约 23,937 star、4,776 fork。git 统计：3,271 个提交、808 个作者邮箱；近 3 个月 337 个提交、113 位作者，每月 100+ 个提交。PyPI 发布节奏：0.7.0（2026-01-05）→ 0.7.1（03-16）→ 0.8.0（06-01）→ 0.9.0（08-14）→ 0.9.1（09-20）。README 列出的采用方很多（字节、Qwen、Kimi、小米、NVIDIA research、微软研究院等），基于它的项目也多（TinyZero、Search-R1、RAGEN、verl-agent、rStar2-Agent、Skywork-OR1 等）【文档】https://pypi.org/project/verl/ 、https://ossinsight.io/analyze/verl-project/verl 、README。
- 解读：verl 社区和变化速度都大很多。好处是功能新、问题容易搜到；坏处是接口改得快（V0 已删，recipe 拆仓并钉在 0.9.1），读到的教程容易过时。

### 3.12 已知局限与坑
- slime【实测】：
  - 样例脚本里有 `pkill -9 python`、`ray stop --force`；
  - sm_120 上 flash 注意力后端不可用；
  - `--save-debug-rollout-data` 与 `--no-save-optim` 冲突；
  - ReTool 样例双重聊天模板、SFT 与 RL 模板不一致；
  - 自带 rollout 指标在拆样本时按片段平均，有偏；
  - 自带 torch_dist→HF 工具在只存模型的检查点上缺 common.pt；
  - 我们自己的 Ray 清理脚本误把 gcs_server 当成受保护进程（这是我们的问题，不是 slime 的）；
  - colocate 时 SGLang 启动期的 /freeze_gc 竞态报错（无害）；
  - 开了 deterministic inference 后两个引擎之间仍有少量不一致（64 条里有 2 条）；
  - 没有 LoRA，也没有 FSDP 后端。
- verl（只写有依据的）：
  - 文档落后于代码，且有自相矛盾【读代码，见 3.9】；
  - `turn_scores`/`tool_rewards` 记录了但不进入优势计算【读代码】；
  - 多输出 agent loop 的奖励被统一成最后一段，代码里有 `TODO: Support output:list[AgentLoopOutput]`（教师 logprob 部分）【读代码】`agent_loop_tq.py`；
  - separate_async 要求非 naive 的 checkpoint 引擎，并要求 train_batch_size = parameter_sync_step × ppo_mini_batch_size【读代码】`trainer_separate_async.py`；
  - sm_120 支持【未核实】。

## 4. 不确定之处汇总
- verl 的一切性能和显存表现、在 sm_120 上的安装可行性、C 组实现方案的数值正确性：**都没有运行过**。
- verl wheelhouse 的 x86_64 CUDA 架构列表；FSDP 改用 sdpa 后能否配合 `use_remove_padding`。
- slime 的 v0.4.0 tag 没有发布说明，"最新版本"只能以 main 的 commit 为准；slime 近一个月提交很少，是否说明节奏放缓还是开发转到下游（如 Miles），不清楚。
- star 和作者数来自不同快照与邮箱去重，只能看量级。

## 5. 选择建议（针对这位用户：个人研究者，AutoDL 租 2–4 卡，做 agentic RL 研究与练手，想同时掌握预训练和后训练）

| 情形 | 建议 | 依据 |
|---|---|---|
| 当前 Text-to-SQL 三组对照及其后续（加种子、加 C-scalar 第四组、换 γ<1） | **继续用 slime** | 环境已在 sm_120 上装通并验证；按轮信用分配已实现，并经 97 个测试和冒烟核对（§3.5）；换框架等于重做环境、重做数值核对 |
| 想学 Megatron 并行、为预训练打基础 | slime 更合适 | Megatron 参数原样透传，和预训练同一套栈（§2、§3.1）；verl 默认推荐 FSDP |
| 显存吃紧，想做 7B–14B 的 LoRA RL，或者需要 vLLM | verl | slime 没有 LoRA，也不内置 vLLM（§3.1、§3.2） |
| 想快速试很多 RL 算法、复现论文 baseline（RLOO、REINFORCE++、OTB、rollout correction 等） | verl | 内置算法和样例明显更多（§3.3） |
| 过程奖励 / 按轮或逐 token 的信用分配做成长期研究方向 | 两者皆可，verl 在表达上更自然 | verl 有逐 token 奖励张量和优势注册器，但要动约 10 行内部代码；slime 不改源码也能做，代价是 token 翻倍，或者自己打补丁（§3.5） |
| 2 卡上想要训推重叠 | verl 的 `colocate_async` 值得试 | slime 的全异步要求分卡（§2）；收益【未核实】 |
| 需要现成的可观测性和轨迹回看 | verl 开箱更完整 | §3.8 |

**综合建议**：本项目做完前不换框架。之后安排一次小成本的 verl 复现：同样的 Qwen3-4B 加 SQL 环境，先做 A 组（不需要改 verl），再做 C 组（按 §3.5 方案），用 FSDP2 加 SGLang、`seq-mean-token-mean`、只减均值。这样有三个收获：一是把本文的"读代码判断"变成实测（尤其是 sm_120 安装、吞吐、按轮方案不翻倍 token 的收益）；二是学到 FSDP/LoRA 那条技术路线；三是之后选型有自己的数据。注意：verl 变化很快，复现时要钉 commit；在 sm_120 机器上先验证 FA2，或者先在 A800 这类主流架构上跑。

---

## 来源（访问日期均为 2026-11-26）
- verl 仓库：https://github.com/volcengine/verl （已迁至 verl-project/verl），commit `64aef647d08113b2dc3643624ec916dbf025926d`（2026-11-26 19:18 +0800，version 0.10.0.dev），本地 `/home/claude/arl/verl_src`
- slime 仓库：https://github.com/THUDM/slime ，commit `79aa41a884ab0bf65222c94418f6357d3c31192b`（2026-11-06 07:32 +0800，= 当日 main HEAD），本地 `/home/claude/arl/slime`
- git 统计：两仓库的 treeless clone（`/tmp/gitstat/`），`git log` 计数
- slime Releases：https://github.com/THUDM/slime/releases （v0.2.3 说明原文："Removed FSDP support"）
- slime 仓库首页：https://github.com/THUDM/slime （star 约 8.3k，提交 1,620）
- verl PyPI：https://pypi.org/project/verl/ （0.9.1，2026-09-20）
- verl v0.9.0 发布说明：https://newreleases.io/project/github/verl-project/verl/release/v0.9.0
- verl 统计：https://ossinsight.io/analyze/verl-project/verl
- verl 文档 Agent Loop：https://verl.readthedocs.io/en/latest/advance/agent_loop.html （最后更新 2025-07-17）
- verl 文档 Multi-turn：https://verl.readthedocs.io/en/latest/sglang_multiturn/multiturn.html （最后更新 2026-05-09）
- 本项目实测记录：`/home/claude/arl/ARL_BRIEF.md`、`work/env/{INSTALL_PLAN,NOTES}.md`、`work/sqlrl/{DESIGN,NOTES}.md`、`work/train/NOTES.md`
