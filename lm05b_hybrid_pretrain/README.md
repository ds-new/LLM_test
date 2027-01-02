# lm05b：0.5B 混合结构（Gated DeltaNet + 门控注意力）从零预训练

用 [pretrain-index](https://github.com/Sudhendra/pretrain-index) 整理的近期预训练技术，从零写了一套 0.5B 语言模型的预训练代码（模型、优化器、数据管线、训练、评估、导出），全部带测试；在 AutoDL 的 2 × A800 上由九个智能体（都由 Claude 担任）协作推进一次 30B token 的训练。

**更新于 2026-12-31，训练和评测都已结束**：阶段 1（24B token，22,889 步）12-29 结束，A/B 对照选了 B 配比，退火（6B token，5,723 步）12-31 03:29 跑完第 28612 步，共约 300 亿 token，五领域平均验证 BPB 0.9519 → 0.9166。英文完形 8 项均值与同 token 的 DataDecide-300M 持平（49.29 对 49.26，按事先登记的规则；换一条评测路径不稳健），比算力相当的 DataDecide-530M step32500 低 1.30 分；数学 BPB 对 Pythia-410M 稳定占优，代码勉强。方案表的 5 项消融补跑完：Value residual 和 ReLU² 明显更好，Peri-LN 不算定论，XSA 和 z-loss 没有明确差别。完整报告、图、程序和每项决定见 [results/lm05b_hybrid_pretrain_v1/](../results/lm05b_hybrid_pretrain_v1/README.md)；模型（第 28612 步的 HF 导出）在 ModelScope 私有仓库。

| 项目 | 内容 |
|---|---|
| 模型 | 527.5M 参数（非嵌入 460.4M），24 层，d=1024，Gated DeltaNet : 门控全注意力 = 3 : 1（Qwen3.5 的层排布），64K 词表，输入输出嵌入共享 |
| 注意力 | 8 头 × 256，2 个 KV 头，逐元素 sigmoid 输出门，QK-norm，部分 RoPE（0.25） |
| Gated DeltaNet | 16 头 × 128，短卷积核长 4，q/k L2 归一化，fla 的 Triton 内核 |
| MLP 与归一化 | SwiGLU 3072，零中心 (1+w) RMSNorm |
| 优化器 | 矩阵参数用 NorMuon（Polar Express 正交化、按头分块、RMS 匹配 0.2、cautious weight decay），其余用 AdamW；ZClip 自适应梯度裁剪 |
| 学习率调度 | WSD：warmup 1000 步 → 恒定 → 可从任一检查点分叉的 1−sqrt 退火 |
| 2 × A800 计划 | 阶段 1 用 24B token（恒定学习率），退火 6B token；全局批 1,048,576 token；实测 38% MFU，约 5.2 天，加消融约 5.7 天 |
| 导出 | 与 Hugging Face `Qwen3_5ForCausalLM` 一一对应（transformers / vLLM / SGLang 可直接加载） |
| 测试 | CPU 149 项（含与 HF Qwen3.5 的逐 logit 对齐、文档隔离、断点续训确定性、融合交叉熵、评测指标与各道闸门、patch v3.1、循环深度、GDN-2 的精确递推、MoE 的路由与均衡损失），GPU 15 项（fla 内核含 GDN-2 对精确递推、FA2 / Flex 注意力、短卷积对参考实现、MoE 的 compile 与 eager 在同样路由下一致） |

![单卡吞吐优化](../results/lm05b_hybrid_pretrain_v1/figures/fig1_single_gpu_throughput.png)

单卡（A800，micro-batch 4 × 4096 token）上，注意力换成 PyTorch 自带的 FlashAttention-2、q/k 的 L2 归一化并进 fla 内核、交叉熵改为分块融合、短卷积换成 fla 的 `causal_conv1d` 之后，一个 micro-step 从 1445 ms 降到 456 ms，MFU 从 13.0% 升到 41.1%。每个配置测一次，没有误差范围；内核分组的口径见报告。

---

## 目录

- [快速开始](#快速开始)
- [模型结构](#模型结构)
- [优化器与训练方案](#优化器与训练方案)
- [数据与分词器](#数据与分词器)
- [九个智能体](#九个智能体)
- [2 × A800 实测](#2--a800-实测)
- [踩过的坑](#踩过的坑)
- [仓库结构](#仓库结构)

---

## 快速开始

在 AutoDL 的 A800 实例上（镜像自带 torch 2.9 / CUDA 12.8）：

```bash
cd lm05b_hybrid_pretrain
bash scripts/env_setup.sh && source /root/autodl-tmp/lm05b_env.sh   # 数据盘上的 venv：fla 0.6.2、transformers 5
python -m pytest -q tests/                                         # CPU 126 项；有 GPU 时再跑 12 项内核测试
python -m torch.distributed.run --standalone --nproc_per_node=2 -m lm05b.tools.bench \
    --model configs/model/main_hybrid.yaml --micro_bsz 8 --accum 2  # 两卡吞吐基准（随机 token）

PRESET=abl bash scripts/prepare_data.sh      # 训练分词器 + 第一遍数据（约 2B token，冻结为 meta_abl.json）
STAGE=tiny MAX_PRIO=P1 bash scripts/ablations_parallel.sh   # 每张卡各跑一组 tiny 消融（P0+P1 共 10 组）
python -m lm05b.tools.summarize_runs --prefix tiny_ --seeds tiny_a0_base_s1,tiny_a0_base_s2 --k 3 --floor 0.003   # G1 表：末步平均 BPB 对两个种子均值，门槛 = max(3 × 种子差, 0.003)

PRESET=lean60 bash scripts/prepare_data.sh   # 第二遍：15B token，约 30 GB 分片，原始文件按批下载、分词后删除
NGPU=2 bash scripts/launch_stage1.sh        # 数据闸门（每个源最多重复 2.5 轮）→ 主配置 60 步短测 → 阶段 1 → 最后的检查点打 KEEP（保留优化器状态，可接着训）
NGPU=2 nohup setsid bash scripts/launch_stage1_v3.sh > /root/autodl-tmp/logs/stage1_launch3.log 2>&1 &   # 12-27 起的续训：衰减补丁 main_hybrid_acap.yaml（衰减上限 620、每步对数衰减下限 −20）加 z-loss 1e-4
NGPU=2 AUTO_SHUTDOWN=1 bash scripts/run_train.sh configs/model/main_hybrid_acap.yaml configs/train/a800x2_anneal.yaml configs/data/anneal_mix.yaml --set z_loss=1e-4   # 退火也要带着补丁，用 main_hybrid.yaml 会悄悄去掉它

python -m lm05b.tools.avg_ckpt --run /root/autodl-tmp/runs/a800x2_anneal --last 4 --out /root/autodl-tmp/runs/avg4
python -m lm05b.eval.bpb --ckpt /root/autodl-tmp/runs/avg4 --data configs/data/stage1_mix.yaml
python -m lm05b.eval.task_data                # MMLU 的 parquet 走直链下载到本地（镜像的列表 API 会 429）
bash scripts/eval_model.sh ckpt /root/autodl-tmp/runs/avg4 /root/autodl-tmp/eval/lm05b_avg4   # 文本 BPB + 完形套件 + DataDecide 连续指标
EVAL_GPU=1 bash scripts/eval_baseline_pythia.sh   # 同算力基线：Pythia-410M step14000 / step19000 / step143000，同一套脚本
python -m lm05b.tools.export_hf --ckpt /root/autodl-tmp/runs/avg4 --tokenizer /root/autodl-tmp/tokenizer --out hf_export --verify
lm_eval --model hf --model_args pretrained=hf_export,dtype=bfloat16 --tasks hellaswag,arc_easy,arc_challenge,piqa,winogrande,cmmlu,ceval-valid
```

- 启动多卡用 `python -m torch.distributed.run`（`run_train.sh` 就是这样启动的）。AutoDL 镜像里裸的 `torchrun` 是系统脚本，worker 进程看不到 venv，会缺 fla 内核。
- 配置可以在命令行覆盖：`--set optim.lr=3e-3 max_steps=200`（训练配置）、`--model_set layer_pattern=A d_ff=3584`（模型配置）。
- 训练从最新的完整检查点自动续训；收到 SIGTERM 时先存检查点再退出。
- 8 卡、50B token 的完整方案用 `PRESET=full` 和 `configs/train/main_*.yaml`，命令见 [README_en.md](README_en.md)。

## 模型结构

`configs/model/main_hybrid.yaml`：每 4 层为一组，前 3 层是 Gated DeltaNet，第 4 层是带输出门的全注意力（层排布 `GGGA`，共 18 层 GDN、6 层注意力）。

- Gated DeltaNet 的序列混合是线性复杂度的门控增量规则，前面接核长 4 的因果短卷积；训练时调用 flash-linear-attention（fla）的 chunk 内核，CPU 上有逐步递推的精确参考实现，测试逐一对拍。
- 注意力头维 256，输出乘逐元素 sigmoid 门（Qwen3.5 的门控注意力，用于缓解 attention sink 和激活尖峰）；只对每个头 25% 的维度加 RoPE。
- 文档之间严格隔离：注意力用 varlen（`cu_seqlens`），GDN 和短卷积在文档边界处重置状态，测试确认跨文档没有信息泄漏。
- 为消融准备的开关（默认关闭）：`value_residual`、`peri_ln`、`xsa`、`mlp_type: relu2`、`attn_gate: headwise`、`gdn_decay: channel`（Kimi 式按通道衰减，KDA）、`gdn_neg_eigval: true`（β ∈ (0, 2)）、循环深度 `loop_start` / `loop_end` / `loop_count` / `loop_inject`（2027-01-01 加入：第 loop_start 到 loop_end−1 层共享权重、连续执行 loop_count 遍，第 2 遍起每遍开头按初值为 0 的逐通道门把进入循环时的隐状态加回去）、`gdn_gates: channel`（Gated DeltaNet-2，2027-01-02 加入：在 KDA 的按通道衰减之上，把 β 拆成按 key 通道的擦除门和按 value 通道的写入门，要与 `gdn_decay: channel` 一起用；GPU 上用 fla 0.6.2 的 chunk_gdn2）、混合专家 `moe_experts` / `moe_top_k` / `moe_d_ff` / `moe_shared_d_ff`（2027-01-02 加入：每层 MLP 换成 moe_experts 个 SwiGLU 专家的 top-k 路由加一个共享专家，不丢 token，路由器用 fp32，均衡损失 `moe_aux_coef` 和 router z-loss `moe_z_coef` 只进梯度）。打开后不能再导出为 Qwen3.5，`ModelConfig.hf_compatible()` 会说明原因。01-01 的 tiny 消融表明同算力下循环比真加层差（中间 4 块跑两遍比 12 个独立块的验证 BPB 高 0.0096），所以主训练不用它，见 results/lm05b_hybrid_pretrain_v1/REPORT.md 第 14 节；01-02 的 tiny 消融表明 GDN-2 与同参数、同算力的宽 FFN 分不开，MoE 在同激活算力下比基线好 0.0236，但主线按总参数定预算，两者都不用，见第 16 节。
- 同规模的纯注意力对照：`configs/model/main_dense.yaml`；消融用的小模型：`tiny_*.yaml`、`proxy_*.yaml`。
- **这份代码就是最终模型（第 28612 步）训练时的版本**，外加 01-01 默认关闭的循环深度选项（关闭时初始化、logits、loss 和全部梯度与原代码逐位相同，24 层主模型也核对过）和 01-02 默认关闭的 GDN-2 门与 MoE 选项（GDN-2 门关闭时，tiny 的默认和 KDA 模型的状态、参数名和 logits 与改动前的代码逐位相同，verify_off_0102.py；MoE 关闭时，tiny 的默认、KDA 和 GDN-2 模型的状态、参数名、logits、训练 loss 与梯度也都逐位相同，verify_off_moe_0102.py；两个脚本在 results/lm05b_hybrid_pretrain_v1/agents/abl_0102/；01-02 实例上全量测试 162 项通过、0 项跳过（实例上的 tests/test_fetch.py 比这份少两项，lm05b/data/fetch.py 相同），容器里 149 项通过、15 项 GPU 测试跳过）。其中 config.py、train.py、data/loader.py、model/gdn.py、scripts/run_train.sh、scripts/launch_stage1.sh、configs/train/long_ctx.yaml 和两个测试是 12-28 部署的 patch v3.1 之后的版本（启动时核对模型配置和 z-loss、记录 GDN 衰减参数、按数据源分的训练 loss、第 0 层门控探针、状态文件与退出码 3 / 4、重复的 `--set` 累加），a800x2_anneal.yaml 和 anneal_ab_* 是退火与 A/B 对照用的配置。12-31 及之前上传到这里的是 12-25 至 12-27 的代码，缺这些改动；部署时每个文件的版本和哈希记在 results/lm05b_hybrid_pretrain_v1/agents/patch_v31/tree/ 与 agents/relay_v2/，循环深度的改动和核对在 agents/abl_0101/。实例上 01-01 的 CPU 测试 124 项通过、12 项 GPU 测试在无 GPU 时跳过；其中 test_fetch.py 是实例上较旧的 17 项版本，本目录的版本多 2 项，19 项在容器里全部通过。
- 12-27 起阶段 1 用 `configs/model/main_hybrid_acap.yaml`：结构和 main_hybrid.yaml 相同，另加 `gdn_a_max: 620`（GDN 衰减率 exp(A_log) 的上限，超过上限的 A_log 不再收到梯度）和 `gdn_g_floor: 20`（每步对数衰减 g 不低于 −20），续训命令同时加 z-loss 1e-4。原因是第 0 层 head 0 的衰减率失控，带出梯度范数尖峰，见 results 报告第 10、12 节；导出到 Hugging Face 格式时 A_log 按上限截断。

## 优化器与训练方案

完整理由、预算和消融计划在 [docs/训练方案.pdf](docs/训练方案.pdf)（Word 原件 [docs/训练方案.docx](docs/训练方案.docx)），2025–2026 年结构、优化器与训练方法的综述在 [docs/预训练近期进展综述.md](docs/预训练近期进展综述.md)。

- 优化器：二维权重矩阵用 NorMuon；嵌入、输出头、归一化和标量参数（含 GDN 的标量参数）用 AdamW（β2 = 0.95）。峰值学习率 4e-3，weight decay 0.1。学习率在闸门 G1（2026-12-26）按 tiny 模型三点扫描定下：1e-3 / 2e-3 / 4e-3 的第 7630 步平均验证 BPB 为 1.2210 / 1.2138 / 1.2088，按方案取最低者；2 × A800 的两份配置已改为 4e-3，`main_*`、`tiny`、`proxy` 配置仍是 2e-3。
- 梯度：ZClip 按梯度范数的滑动统计自适应裁剪，另有全局 1.0 的上限；损失按 token 求和再归一，梯度累积与单步等价。
- 调度：WSD。阶段 1 只跑 warmup 和恒定段；退火从阶段 1 的最后一个检查点分叉，在 anneal 数据配比上把学习率降到 0。
- 精度与编译：bf16 自动混合精度，按层的 `torch.compile`，交叉熵分块融合（前向时一起算出梯度，不存完整 logits）。
- 2 × A800 的两份配置：`configs/train/a800x2_stage1.yaml`（24B token，22,889 步）和 `a800x2_anneal.yaml`（6B token）。每卡 micro-batch 8、累积 16 步凑成 1M token 的全局批。

## 数据与分词器

数据主要从 ModelScope 下载（实测单实例约 7.4 MB/s），网页代码语料只在 Hugging Face 上，走 hf-mirror。`lm05b/data/fetch.py` 按批处理：下载一批原始文件 → 分词成 uint16 分片 → 删除原始文件 → 达到目标 token 数就停。中断后从 `progress.json` 续跑，下一遍提高目标时不会重复下载。

| 目录 | 来源 | abl（第一遍） | lean60（2 卡方案） |
|---|---|---|---|
| fineweb_edu（+ score≥4 切片） | HuggingFaceFW/fineweb-edu，sample/100BT | 0.6B + 0.12B | 5.0B + 0.9B |
| zh_fineweb_edu、zh_fineweb_edu_score4 | opencsg/Fineweb-Edu-Chinese-V2.1，3_4、4_5 | 0.45B、0.1B | 3.0B、1.0B |
| code | OpenCoder-LLM/opc-fineweb-code-corpus（hf-mirror） | 0.25B | 1.8B |
| code_anneal | OpenCoder 退火语料（algorithmic_corpus、synthetic_code_snippet、synthetic_qa） | 0.08B | 0.6B |
| finemath（+ score≥4 切片） | HuggingFaceTB/finemath，finemath-3plus | 0.2B + 0.04B | 1.2B + 0.5B |
| wiki | wikimedia/wikipedia，20231101.zh 和 .en | 0.15B | 1.0B |
| finephrase（可选，消融 a14） | HuggingFaceFW/finephrase | 0.25B | — |

`PRESET=full`（58.5B token）给 8 卡方案用。两条 lane 并行，一条在下载时另一条在分词；某条 lane 失败后可以用 `LANES=a` 或 `LANES=b` 单独重跑。

分词器：字节级 BPE，64K 词表，在 1.5e9 字符的加权样本上训练（英文 40%、中文 30%、代码 12%、数学 10%、中文维基 8%）。审计取每个数据源 2000 篇文档：

| 数据源 | 本项目 64K（bytes/token） | Qwen3 151K（bytes/token） |
|---|---|---|
| 中文 FineWeb-Edu | 5.04 | 4.34 |
| 中文维基 | 3.91 | 3.40 |
| 网页代码 | 4.23 | 4.51 |
| FineMath | 2.54 | 2.57 |
| 英文 FineWeb-Edu | 4.33 | 待测 |

词表不到 Qwen3 的一半，中文反而少用约 15% 的 token，代码多用约 6%。

## 九个智能体

章程在 [agents/AGENTS.md](agents/AGENTS.md)。九个智能体都由 Claude 担任：决策智能体在每次定时检查时依次履行其余八个的职责，判断都由 Claude 做出，不用固定规则代替。

| 智能体 | 职责 |
|---|---|
| 决策 | 调度其余智能体，判定闸门 G0–G2，决定启动、停止、回滚、删除、关机；删除用户已有数据、改目标或加预算先问用户 |
| 环境 | venv 与依赖、缓存目录、GPU 与磁盘健康、测试和吞吐基准 |
| 数据 | 从 ModelScope 取数、清洗过滤、分词、核对 token 数、冻结消融数据 |
| 模型框架 | 代码与配置、fla 内核对拍、开关能否导出 |
| 模型训练 | 消融队列、阶段 1、退火的启动与续训，检查点，wandb |
| 测试评估 | 各域 BPB、下游基准、检查点平均、导出校验、样例生成 |
| 结果分析 | 排名、loss 尖峰与梯度诊断、与预期对比 |
| 建议 | 每次报告给出改进建议 |
| 整体计划分析 | 每次检查复核方案能否达到目标，调整预算和时间表 |

阶段与闸门：S0 环境（G0：测试全过、主模型 MFU ≥ 30%、峰值显存 < 75 GB）→ S1 第一遍数据与分词器审计 → S2 tiny 消融（G1 定骨干、学习率和开关）→ S3 第二遍数据 → S4 阶段 1 → S5 退火、平均、导出、评测，结束后关机。

运行时：`lm05b/agents/watchdog.py` 每分钟把 GPU、磁盘、任务和日志尾部写进 `status.json`；`pipeline.sh` 是两次检查之间的常备指令（数据冻结后自动开始消融）；每次检查写一份九节的综合报告，决定记在 `decisions.md`。本次运行的这些文件都在 [results/lm05b_hybrid_pretrain_v1/agents/](../results/lm05b_hybrid_pretrain_v1/agents/)。

## 2 × A800 实测

AutoDL，2 × A800 80GB PCIe（无 NVLink），随机 token，每卡每步 65,536 token：

| 配置 | ms/step | token/s/GPU | MFU | 峰值显存 |
|---|---|---|---|---|
| FlexAttention，micro 4（最初） | 3338 | 9.8k | 11.2% | 63.4 GB |
| FA2 + 融合 L2 归一化、CE，micro 4（G0） | 2188 | 30.0k | 34.2% | 51.2 GB |
| + fla 短卷积，micro 4 | 2023 | 32.4k | 37.0% | 40.3 GB |
| + fla 短卷积，micro 8（采用） | 1965 | 33.3k | 38.1% | 67.4 GB |
| 同上 + expandable_segments | 1962 | 33.4k | 38.2% | 67.4 GB |

MFU = token/s × 3.566 GFLOPs/token ÷ 312 TFLOPS。短卷积换内核之前 micro 8 会爆显存。单卡 4 个 micro-step 加优化器约 1957 ms，两卡 2023 ms/step，PCIe 上的梯度同步约占 3%。

## 小模型评测与同算力基线

0.5B 这个规模上，MMLU 选择题口径的准确率接近随机、噪声很大，所以评测以 BPB 和完形（cloze）口径为主。`scripts/eval_model.sh` 对 lm05b 检查点和 Hugging Face 模型走同一套流程：

- `lm05b.eval.bpb_text`：把五个域的验证分片解码成文本，按 UTF-8 字节算 BPB，不同分词器之间可以直接比；
- `lm05b.eval.lm_eval_wrapper`：lm-evaluation-harness 的完形套件（hellaswag、ARC、PIQA、WinoGrande、OpenBookQA、LAMBADA、SocialIQA、BoolQ，MMLU 用 continuation 口径），并按 DataDecide（Magnusson 等，2025）的定义另算连续指标：按字符归一化的正确答案概率、与最强错误答案的差、正确答案的 BPB。小实验里，这些连续指标预测哪种配置在大规模上更好，比准确率更可靠。

同算力基线 `scripts/eval_baseline_pythia.sh` 用同一套脚本测 Pythia-410M 的公开中间检查点：step14000（29.4B token，与本方案 30B 同 token 数）、step19000（39.8B token，按 6ND 约同算力）和 step143000（最终 300B）。注意验证文本 BPB 用的是本方案自己的数据分布，其中中文 Pythia 几乎没学过，比较时以英文、代码、数学和完形任务为准。评测依赖装在单独的 `envs/lm05b_eval` 里，不动训练环境。

两点口径：`bpb_text` 每篇验证文档只取前 32 KB（`--max_doc_bytes`，默认 32768；`eval_model.sh` 里用 `EVAL_MAX_DOC_BYTES` 改），否则数学域里三篇异常文档（两个写成数字的超大数、一份重复的习题答案）会占约 70% 的 token；Hugging Face 模型按保存时的精度运行（`--dtype auto`；`eval_model.sh` 里用 `EVAL_DTYPE` 改），所以 Pythia 用 fp16，与它训练时一致：改用 bf16 时，官方 lm-eval 命令行测得的 LAMBADA 准确率从 0.517 降到 0.474。lm05b 检查点用 bf16。

## 踩过的坑

- **裸 `torchrun` 用的是系统 Python**：worker 进程看不到 venv 里的 fla，GDN 悄悄退回逐步递推的参考实现并爆显存。改用 `python -m torch.distributed.run`，并让 GPU 上缺 fla 时直接报错。
- **镜像里的 flash_attn 缺 CUDA 扩展**（`flash_attn_2_cuda` 不存在）：改用 PyTorch 自带的 FA2 varlen 内核（`aten::_flash_attention_forward/backward`），包成和 `flash_attn_varlen_func` 同样的接口。
- **FlexAttention 在 head_dim 256 下反向很慢**：一个 micro-step 1322 ms 的 GPU 时间里它占 715 ms。
- **分词器训练吃内存**：BPE 训练要把所有不同的预分词放进内存，中文长串多且大多唯一，3e9 字符的样本超过 188 GB 还在涨，降到 1.5e9（峰值约 117 GB）。
- **`nproc` 只看 `OMP_NUM_THREADS`**：AutoDL 镜像设为 8，实际 cgroup 配额是 28 核；数据脚本改为读 cgroup 配额。
- **ModelScope 列目录接口会读超时**：原来只有下载有重试，一次超时就让整条数据 lane 退出。现在列目录按 5/10/20/40/80 秒退避重试，失败的数据源整源重跑。
- **剖析工具的分组关键字**：FA2 内核名字里的 flash 含有 GDN 的关键字 fla，被算进了 GDN；已改为先判注意力。
- **abl 预设一批 5 GB 偏大**：第一遍里英文 FineWeb-Edu 一批就超出目标 2.6 倍（多出的 token 会计入下一遍，不浪费，但消融开始得更晚）。
- **YAML 1.1 把 `1e-3` 读成字符串**：PyYAML 按 YAML 1.1 解析，没有小数点的科学计数法不算浮点数，`--set optim.lr=1e-3` 这类覆盖成了字符串，三组消融一启动就报 TypeError。现在 `lm05b/config.py` 按字段类型把数字字符串转成数字，测试会逐项检查消融队列里的每个覆盖。
- **用 bf16 评测 Pythia**：Pythia 是 fp16 训练的，bf16 推理时 LAMBADA 从 0.517 掉到 0.474（官方 lm-eval 命令行复核）。现在 Hugging Face 模型默认按保存时的精度运行。
- **验证集里的异常文档**：数学验证集前 4.3 MB 中，三篇文档占了约 70% 的 token，文本 BPB 被它们主导。现在每篇只取前 32 KB。

## 仓库结构

```
lm05b/model/      layers.py（归一化、部分 RoPE、文档掩码、注意力后端、门控注意力、MLP）
                  gdn.py（Gated DeltaNet / KDA 式通道衰减：fla 内核 + 精确参考实现）、model.py（含分块融合交叉熵）
lm05b/optim/      normuon.py（NorMuon / Polar Express / 按头分块 / CWD）、build.py（AdamW 分组、WSD、ZClip）
lm05b/data/       train_tokenizer.py、prepare.py、fetch.py（流式：下载 → 分词 → 删除）、loader.py（确定性、可续的配比采样）、readers.py
lm05b/train.py    DDP 训练：bf16、按层 torch.compile、token 求和损失、遥测、评估、检查点
lm05b/eval/       bpb.py、bpb_text.py、lm_eval_wrapper.py、proxy_metrics.py、task_data.py、generate.py
lm05b/tools/      export_hf.py、avg_ckpt.py、flops.py、bench.py、profile_step.py、summarize_runs.py、check_data.py、check_smoke.py、keep_ckpt.py
lm05b/agents/     watchdog.py（status.json；可选的空闲关机）
agents/           AGENTS.md（九智能体章程）、decisions.md（模板）
configs/          model/（main、proxy、tiny 的 hybrid 与 dense）、train/（a800x2、main、proxy、tiny、长上下文）、data/（配比）
scripts/          env_setup.sh、setup_autodl.sh、prepare_data.sh、ablations.sh、ablations_parallel.sh、run_train.sh、pack_wandb_offline.sh
tests/            CPU 126 项 + GPU 12 项
docs/             训练方案（PDF 与 Word）、预训练近期进展综述
```

每次训练都记到 wandb（`wandb_mode: auto`：有 `WANDB_API_KEY` 或 `~/.netrc` 时在线，否则离线）。离线记录由 `scripts/pack_wandb_offline.sh` 打包成 `/root/autodl-tmp/wandb_offline_*.tar.gz`。注意它是 runs/ 下所有项目的累积包：主训练和消融混在一起，整包用 `--project lm05b` 同步会把消融也记到主项目里。所以请用按项目分开的包（见 results/lm05b_hybrid_pretrain_v1/README.md）：拷到 Mac 的 `~/Downloads` 后执行 `tar xzf <包> && wandb sync --project <project> wandb/offline-run-*`，主训练用 `lm05b`，消融用 `lm05b-ablations`。

模型权重、检查点、分词后的数据和下载的原始数据不随源码发布。
