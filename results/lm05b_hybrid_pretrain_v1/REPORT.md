# lm05b 运行报告：吞吐闸门、分词器、数据与闸门 G1

- 更新时间：2026-12-26 01:15（北京时间）；第 1–8 节写于 12-25 15:00，第 9 节为 tiny 消融、闸门 G1 与阶段 1 启动
- 机器：AutoDL，2 × A800 80GB PCIe（无 NVLink），28 核 CPU 配额，240 GB 内存，数据盘 130 GB
- 当前阶段：S4 阶段 1 训练中（12-26 00:22 启动）；**还没有可评测的检查点**
- 代码：[lm05b_hybrid_pretrain/](../../lm05b_hybrid_pretrain/README.md)；方案：[训练方案.pdf](../../lm05b_hybrid_pretrain/docs/训练方案.pdf)

## 结论

1. **吞吐闸门 G0 通过。** 两卡 DDP 实测 33.3k token/s/GPU、MFU 38.1%、峰值显存 67.4 GB（micro-batch 8），满足 G0 的“MFU ≥ 30%、峰值 < 75 GB”。
2. **四处内核替换把单卡 MFU 从 13.0% 提到 41.1%**：注意力换 PyTorch 自带的 FlashAttention-2、q/k 的 L2 归一化并进 fla 内核、交叉熵分块融合、短卷积换 fla 的 `causal_conv1d`。两卡从最初的 11.2% 提到 38.1%。
3. **64K 分词器通过审计，不复训。** 中文网页 5.04 bytes/token（约 1.68 字/token）、英文 4.33，高于复训阈值（中文 3.0、英文 4.0）；同一批文档上，中文比 Qwen3 的 151K 词表少用约 15% 的 token，代码多用约 6%。
4. **计划可在约 5.7 天两卡算力内完成**：消融约 0.5 天、阶段 1（24B token）约 4.2 天、退火（6B token）约 1.0 天，比原计划多约 5%，不再需要缩减到 20B + 5B。
5. **第一遍数据出过一次故障，已修复。** ModelScope 列目录接口读超时，让数据 lane B 在第一个请求就退出；补上重试后单独重跑，消融会在数据冻结后自动开始。
6. **闸门 G1 已定，阶段 1 已启动（第 9 节）。** 10 组 tiny 消融保留了混合结构、NorMuon、cautious weight decay 和 WSD，峰值学习率改为 4e-3；两卡 60 步短测通过，阶段 1 于 12-26 00:22 开跑。

## 1. 方案概要

0.5B 混合结构（24 层，Gated DeltaNet : 门控注意力 = 3 : 1，Qwen3.5 布局，64K 词表），NorMuon + AdamW，WSD 调度，30B token（阶段 1 24B + 退火 6B），全局批 1M token。九个智能体都由 Claude 担任，按 [AGENTS.md](agents/AGENTS.md) 的阶段与闸门推进：S0 环境（G0）→ S1 第一遍数据与分词器审计 → S2 tiny 消融（G1）→ S3 第二遍数据 → S4 阶段 1 → S5 退火、平均、导出、评测。

## 2. 环境

- venv 建在数据盘（`/root/autodl-tmp/envs/lm05b`），复用镜像的 torch 2.9.0 / CUDA 12.8，新增 flash-linear-attention 0.6.2、transformers 5.27.1；系统盘只剩约 4 GB，所有缓存都放数据盘。
- 镜像自带的 flash_attn 2.8.3 缺 CUDA 扩展，改用 PyTorch 内置的 FA2 varlen 内核。
- 裸 `torchrun` 是系统脚本，worker 看不到 venv 里的 fla，GDN 会悄悄退回参考实现并爆显存；改为 `python -m torch.distributed.run`，GPU 上缺 fla 时直接报错。
- `nproc` 受 `OMP_NUM_THREADS=8` 影响，实际 cgroup 配额是 28 核；数据脚本改读配额。
- 测试：CPU 73 项通过、10 项 GPU 测试在 CPU 上跳过；实例上 GPU 测试此前 7/7，新增的短卷积测试 3/3，fetch 测试 17/17（日志在 [logs/](logs/)）。

## 3. 吞吐：从 11% 到 38% MFU

![单卡吞吐优化](figures/fig1_single_gpu_throughput.png)

图 1　单卡吞吐优化。a：四个配置的单卡 MFU；b：一个 micro-step 的 GPU 内核时间按类别分解。单张 A800，主模型（527.5M 参数），micro-batch 4 × 4096 token，随机 token，约每 1500 token 一个文档分隔符。每个配置测一次：墙钟时间和 MFU 是预热后 3 个 micro-step 的平均，内核时间取自 1 个被剖析的 micro-step，没有重复测量，所以没有误差范围。MFU = token/s × 3.566 GFLOPs/token ÷ 312 TFLOPS（bf16 峰值）。剖析工具原来的关键字规则把 FA2 内核（名字含 flash）算进 GDN、把 FlexAttention 的模板内核算进 Inductor 融合核，图中按日志里逐核列出的时间移回注意力；日志没列出的小内核保持原分组。前三个配置的短卷积由 Inductor 融合核完成，只有最后一个配置单列。

| 单卡配置 | 一个 micro-step | MFU | 峰值显存 | 注意力 | 矩阵乘 | GDN | 短卷积 | Inductor 融合核 | 其他 |
|---|---|---|---|---|---|---|---|---|---|
| FlexAttention（起点） | 1445 ms | 13.0% | 59.7 GB | 725.9 | 224.6 | 57.6 | — | 138.9 | 174.6 |
| SDPA 显存高效注意力 | 955 ms | 19.6% | 61.2 GB | 340.0 | 223.9 | 58.0 | — | 138.3 | 178.1 |
| FA2 + 融合 L2 归一化、CE | 566 ms | 33.1% | 54.9 GB | 21.4 | 233.5 | 66.4 | — | 139.3 | 92.4 |
| + fla 短卷积内核 | 456 ms | 41.1% | 37.2 GB | 21.5 | 226.2 | 66.5 | 39.1 | 66.4 | 23.2 |

后六列是一个 micro-step 的 GPU 内核时间（ms），数据在 `tables/single_gpu_profile.csv`。

- FlexAttention 在 head_dim 256 下的反向（`triton_tem_fused_zeros_1`）一项就占 715 ms；换成 FA2 后注意力只剩 21 ms。
- 短卷积原来是带文档掩码的 PyTorch 卷积，前后向都落在 Inductor 融合核和逐元素拷贝里。换成 fla 的 `causal_conv1d`（文档边界作 `cu_seqlens`）后，这两类合计从 232 ms 降到 90 ms，新内核本身 39 ms；峰值显存也降了 18 GB。
- 剩下的时间里矩阵乘约占一半，GDN、短卷积、逐元素融合核和其他合计约 44%，这部分是混合结构相对纯注意力结构的额外开销。

两卡 DDP（每卡每步 65,536 token）：

| 两卡配置 | ms/step | token/s/GPU | MFU | 峰值显存 |
|---|---|---|---|---|
| FlexAttention，micro 4（最初） | 3338 | 9.8k | 11.2% | 63.4 GB |
| FA2 + 融合 L2 归一化、CE，micro 4（G0） | 2188 | 30.0k | 34.2% | 51.2 GB |
| + fla 短卷积，micro 4 | 2023 | 32.4k | 37.0% | 40.3 GB |
| + fla 短卷积，micro 8（采用） | 1965 | 33.3k | 38.1% | 67.4 GB |
| 同上 + expandable_segments | 1962 | 33.4k | 38.2% | 67.4 GB |

数据在 `tables/two_gpu_bench.csv`。单卡 4 × 456 ms 加优化器 133 ms ≈ 1957 ms，两卡 2023 ms/step，PCIe 上的梯度同步约占 3%。短卷积换内核之前 micro 8 会爆显存；现在 micro 8 比 micro 4 快 2.9%，阶段 1 和退火都改用 micro 8（累积 16 步，全局批不变），启动脚本默认开 expandable_segments。真实数据前 200 步的峰值若超过约 74 GB，就退回 micro 4。

## 4. 分词器

![两种词表的分词效率](figures/fig2_tokenizer_vs_qwen3.png)

图 2　两种词表的分词效率。每个数据源取分词器审计时最后一个原始文件的前 2000 篇文档，两种分词器编码同一批文档（不加特殊符号）；bytes/token = UTF-8 字节数 ÷ token 数，越大越省 token。Qwen3 词表取自 Qwen3-VL-4B（geo3k 实验的最佳模型）的 tokenizer.json。英文的审计文件在对比时已被数据流程删除，Qwen3 一侧待测。每个数据源统计一次，没有误差范围。

| 数据源 | 文档 | 本项目 64K | Qwen3 151K | 同样文本 Qwen3 多用的 token |
|---|---|---|---|---|
| 中文 FineWeb-Edu（3_4） | 2000 | 5.04 | 4.34 | +16.2% |
| 中文维基 | 2000 | 3.91 | 3.40 | +14.9% |
| 网页代码 | 2000 | 4.23 | 4.51 | −6.1% |
| FineMath | 2000 | 2.54 | 2.57 | −1.5% |
| 英文 FineWeb-Edu | 2000 | 4.33 | 待测 | — |

数据在 `tables/tokenizer_vs_qwen3.csv`，原始统计在 `tokenizer/fertility.json` 和 `tokenizer/fertility_vs_qwen3.json`。

- 字节级 BPE，64K 词表，在 1.5e9 字符的加权样本上训练（英文 40%、中文 30%、代码 12%、数学 10%、中文维基 8%）。
- 第一次用 3e9 字符的样本时，BPE 训练的常驻内存超过 188 GB 还在涨（中文长串让不同的预分词数暴增，容器上限 240 GB），中止后降到 1.5e9，峰值约 117 GB。
- 结论：中文比 Qwen3 更省 token，代码稍差，数学持平；高于复训阈值，不复训。

## 5. 第一遍数据

- 第一遍（`PRESET=abl`，目标约 2B token）分两条 lane 并行：lane A 是英文 FineWeb-Edu、FineMath、维基，lane B 是中文 FineWeb-Edu、网页代码、OpenCoder 退火代码语料。
- **故障**：lane B 的第一个请求是 ModelScope 的列目录接口，读超时（`TimeoutError: The read operation timed out`），而 `fetch.py` 只有下载有重试，列目录没有，整条 lane 就退出了。原流程会在 lane A 结束后报 “lane failed”，不冻结消融数据。
- **修复（补丁 7）**：列目录按 5/10/20/40/80 秒退避重试，403/404 不重试；一个数据源失败后整源重跑（可续跑）；`prepare_data.sh` 新增 `LANES=a/b`，可以单独重跑一条 lane。[agents/data_resume.sh](agents/data_resume.sh) 14:47 起单独重跑 lane B，等原流程跑完 lane A 后重跑 `run_data.sh`：续跑 → 冻结 `meta_abl.json` → 出现 `ABL_DATA_READY` → `pipeline.sh` 自动开始 tiny 消融 → 第二遍（lean60）。
- **进度**：英文 FineWeb-Edu 一批 2 个文件（4.31 GB 原始数据）得到 1.58B token，是目标 0.6B 的 2.6 倍，分词速度约 2M token/s/lane；score≥4 切片 0.11 / 0.12B，还要再处理一批才能补齐。多出的主数据会计入第二遍，不浪费，但消融会因此晚开始；abl 预设应把每批的原始数据量从 5 GB 调小。

## 6. 磁盘清理

用户 14:18 同意“删除磁盘中历史的内容，保留最佳的训练结果”。14:25 删除了可以重新下载或重建的内容，约 74 GB：Qwen3-VL-32B-Thinking 模型（63 GB，ModelScope 可重下）、一个空模型目录、latent_recurrent_depth 的分词数据与缓存（8.1 GB）、三个下载的多模态数据集（2.1 GB）、两个缓存和虚拟环境（0.9 GB）以及回收站。保留：geo3k 第 4 轮的最佳模型（8.3 GB）、各轮日志与指标、latent_recurrent_depth 的输出与代码文档、analysis、n5 以及全部代码。数据盘剩余空间从 46 GB 变为约 117 GB。

## 7. 计划复核

- 时间：按采用的 micro 8（两卡 66.6k token/s），阶段 1 约 4.17 天、退火约 1.04 天，加消融约 0.5 天，共约 5.7 天；上一次估计是 6.3 天，原计划按 40% MFU 估算。
- 磁盘：lean60 分词数据约 30 GB；阶段 1 保留最近 3 个检查点（最新 2 个含优化器状态）加每 5000 步一个只含权重的里程碑，峰值约 24 GB；合计约 60 GB，低于剩余空间。
- 目标：章程的目标是在约 30B token 内训练出同算力下质量领先、可导出为 Qwen3.5、能接 SFT / RL 的 0.5B 基座。30B token（约 60 token/参数）在 6 天内训完是可行的；质量能否达标，要看 G1 的消融结论和阶段 1 中期的 BPB 与下游评测。

## 8. 建议与下一步

1. 阶段 1 开跑时先看真实数据前 200 步的峰值显存，确认 micro 8 有余量。
2. abl 预设的 `BATCH_BYTES` 改为按目标缩小（例如 1.5e9），避免第一遍过量处理、推迟消融。
3. 可以再试的提速：用 10 分钟的 bench 试 `torch.compile` 的 max-autotune-no-cudagraphs（只编 MLP 和注意力块）；检查逐元素融合核和其他（约 20%）里的 bf16 / fp32 拷贝。
4. 英文分词对照在下一个 FineWeb-Edu 原始文件下载完成后补测。
5. 下一步：第一遍数据冻结 → 16 组 tiny 消融（P0 + P1）→ G1 定骨干、学习率和开关 → 阶段 1。

## 9. tiny 消融、闸门 G1 与阶段 1 启动（2026-12-26 01:15）

- 10 组 tiny 消融（72.5M 参数，1B token，7630 步）全部完成。G1 看第 7630 步的平均验证 BPB，参照为两颗种子的均值 1.2138，门槛 0.003（种子差的三倍，且不小于 0.003）：

| 组 | 改动 | 平均 BPB | 与基线差 | 结论 |
|---|---|---|---|---|
| a0_lr4e-3 | 峰值学习率 4e-3 | 1.2088 | −0.0050 | 更好 |
| a3_no_cwd | 关掉 cautious weight decay | 1.2114 | −0.0024 | 无明显差异 |
| a14_finephrase | 数据加入 FinePhrase | 1.2124 | −0.0014 | 无明显差异 |
| a3_muon_plain | 普通 Muon（不用 NorMuon） | 1.2138 | +0.0000 | 无明显差异 |
| a11_d2z | 线性衰减到 0 | 1.2188 | +0.0050 | 更差 |
| a0_lr1e-3 | 峰值学习率 1e-3 | 1.2210 | +0.0071 | 更差 |
| a1_dense | 纯注意力 | 1.2224 | +0.0086 | 更差 |
| a2_adamw_lr2e-3 | 矩阵参数改用 AdamW | 1.2294 | +0.0156 | 更差 |

- 决定：保留混合结构、NorMuon、cautious weight decay 和 WSD 加末段退火，不加 FinePhrase；峰值学习率按方案的规则（取 BPB 最低者）从 2e-3 改为 4e-3。4e-3 在扫描的边缘，也没有经过 proxy 复核；不过在同一学习率比例下，主模型每步的相对更新幅度与 tiny 4e-3 几乎相同，而 tiny 在峰值下没有出现尖峰。
- 两卡 60 步短测通过：71.6k tok/s（每卡 35.8k，MFU 40.9%），显存峰值 67.4 GB。阶段 1 于 12-26 00:22 启动，前 200 步 loss 从 11.28 降到 5.21，没有异常。
- 同算力对照：Pythia-410M 在真正的 fp16 下，八项完形平均在 step14000（29.4B token）为 43.77、step19000 为 44.43。阶段 1 结束时（24B token）与 step14000 算力相当，以 43.77 为门槛；文本 BPB 门槛（每篇 32 KB 上限）为英文网页 0.9439、代码 1.0725、数学 0.9848。
- 数据配比：用户 12-26 06:26 同意提高英文比例。06:31 在第 1497 步用信号存下检查点，改用 configs/data/stage1_mix_en55.yaml 续训：英文网页 0.42 → 0.55，中文网页 0.25 → 0.15，维基 0.08 → 0.05，代码和数学不变；各数据源的读取位置照旧，停机约 1 分钟。整个阶段 1 的英文约 13.0B token（原计划 10.1B，读约 2.05 遍），中文约 3.8B（原 6.0B），见 tables/stage1_mix_switch.csv。
- 时间表：按实测吞吐，阶段 1 约 12-29 22:30 结束，退火、导出和评测约 12-31 00:20 全部完成（按基准吞吐约 12-31 08:15；时间表第 8 版）。
- 细节见 [agents/reports/2026-12-26_0000.md](agents/reports/2026-12-26_0000.md)；表格为 tables/g1_final.csv、pythia410m_baseline.csv、timeline_estimate.csv。

## 附：本目录的文件

见 [README.md](README.md)。
