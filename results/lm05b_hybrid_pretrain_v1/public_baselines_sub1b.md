# 0.5B 级公开基座模型的训练量与评测指标

公开的 0.5B 级基座模型，评测分数首先由训练 token 数决定，其次才是结构和数据配方。同一个模型换一套评测，MMLU 最多差 17.6 个点，所以只有同一口径下的数字能直接比较。lm05b 计划用 30B token、约 9.5e+19 FLOPs（6ND，N 取总参数），与 Pythia 和 Gated DeltaNet 论文里的研究型运行同一档；Qwen、SmolLM2、Gemma 这些产品模型训练了 4T 至 36T token，算力是 lm05b 的 92 至 1,356 倍。

## 公开模型的数字

### 训练量与配方

| 模型 | 参数（M） | 训练 token | 每参数 token | 算力（6ND，相对 lm05b） | 配方要点 | 来源 |
|---|---|---|---|---|---|---|
| lm05b（本方案） | 527.5 | 30B | 57 | 1.00× | 3:1 混合（Gated DeltaNet + 门控注意力），NorMuon，WSD，峰值 lr 4e-3（G1 定），中英代码数学混合，64K 词表 | 本项目 |
| Pythia-410M step14000 | 410 | 29.4B | 72 | 0.76× | Adam(0.9, 0.95)，余弦降到峰值的 10%，预热 1%，wd 0.01，每步 1024×2048 token，fp16，Pile | [Biderman 2023](https://doi.org/10.48550/arXiv.2304.01373) |
| Gated DeltaNet 400M（消融） | 400 | 15B | 38 | 0.38× | FineWeb-Edu | [Yang 2024](https://doi.org/10.48550/arXiv.2412.06464) |
| Alfa 1 | 520 | 80B | 154 | 2.63× | 西英双语，从零训练，保留可续训的稳定段分支 | [Legaz-Aparicio 2026](https://doi.org/10.48550/arXiv.2612.14880) |
| Gated DeltaNet / Transformer++ 1.3B | 1300 | 100B | 77 | 8.21× | AdamW 峰值 4e-4，wd 0.1，余弦，预热 1B token，每批 0.5M token，4K 上下文，FineWeb-Edu，Llama 2 分词器（32K） | [Yang 2024](https://doi.org/10.48550/arXiv.2412.06464) |
| Pythia-410M 训满 | 410 | 300B | 732 | 7.77× | 同 step14000 | [Biderman 2023](https://doi.org/10.48550/arXiv.2304.01373) |
| SmolLM2-360M | 362 | 4T | 11,050 | 92× | 单阶段 WSD（最后 20% 退火），峰值 lr 3e-3，GQA；DCLM（按 FineWeb-Edu 分类器过滤）、Stack-Edu、FineMath 等 | [Ben Allal 2025](https://doi.org/10.48550/arXiv.2502.02737) |
| MobileLLM-R1-360M | 359 | 4.2T | 11,699 | 95× | 约 2T 精选数据重采样到 4.2T | [Zhao 2025](https://doi.org/10.48550/arXiv.2509.24945) |
| Gemma-3-270M | 268 | 6T | 22,388 | 102× | 未在所读来源中给出 | [Zhao 2025](https://doi.org/10.48550/arXiv.2509.24945) |
| Qwen2.5-0.5B | 494 | 18T | 36,437 | 562× | 未在所读来源中给出 | [Qwen 2024](https://doi.org/10.48550/arXiv.2412.15115) |
| Qwen3-0.6B-Base | 596 | 36T | 60,403 | 1,356× | 未在所读来源中给出 | [Yang 2025](https://doi.org/10.48550/arXiv.2505.09388) |
| Qwen3.5-0.8B-Base | 800 | 未公布 | 无 | 无 | 24 层，6×(3 层 Gated DeltaNet + 1 层门控注意力)，宽 1024，与 lm05b 同一布局；训练 token 数未公布 | [Qwen3.5-0.8B-Base 模型页](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) |

`tables/public_sub1b_training.csv`

Qwen 的训练 token 数取自 [Zhao 2025](https://doi.org/10.48550/arXiv.2509.24945) 与 [Legaz-Aparicio 2026](https://doi.org/10.48550/arXiv.2612.14880) 的汇总表，两表一致；Gemma 的取自前者。

研究型运行公开了完整配方。Pythia 用 Adam 和余弦调度，每步约 2M token，以 fp16 训练 [Biderman 2023](https://doi.org/10.48550/arXiv.2304.01373)；Gated DeltaNet 的 1.3B 对比在 FineWeb-Edu 上用 AdamW、峰值学习率 4e-4、每批 0.5M token、4K 上下文 [Yang 2024](https://doi.org/10.48550/arXiv.2412.06464)。产品模型里，SmolLM2-360M 用单阶段 WSD，最后 20% 退火，峰值学习率 3e-3，是上表中与 lm05b 的调度最接近的公开配方 [Ben Allal 2025](https://doi.org/10.48550/arXiv.2502.02737)。Qwen3.5-0.8B-Base 与 lm05b 的结构布局相同：24 层，每 4 层为 3 层 Gated DeltaNet 加 1 层门控注意力，宽 1024；模型页没有公布训练 token 数，也没有基座模型的评测 [Qwen3.5-0.8B-Base 模型页](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base)。

### 同算力档

LAMBADA、PIQA、WinoGrande、ARC-e、SIQA、BoolQ 取 acc，HellaSwag 与 ARC-c 取 acc_norm，零样本，八项取平均（Gated DeltaNet 论文的口径）。

| 模型 | 训练 token | 算力（相对 lm05b） | LAMBADA | PIQA | HellaSwag | WinoGrande | ARC-e | ARC-c | SIQA | BoolQ | 八项平均 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Pythia-410M step14000 | 29.4B | 0.76× | 40.99 | 63.82 | 33.74 | 51.70 | 46.93 | 22.10 | 37.05 | 53.85 | 43.77 |
| Transformer++ 1.3B | 100B | 8.21× | 42.60 | 70.02 | 50.23 | 53.51 | 68.83 | 35.10 | 40.66 | 57.09 | 52.25 |
| Gated DeltaNet 1.3B | 100B | 8.21× | 46.65 | 72.25 | 55.76 | 57.45 | 71.21 | 38.39 | 40.63 | 60.24 | 55.32 |
| Gated DeltaNet-H1 1.3B | 100B | 8.21× | 47.73 | 72.57 | 56.53 | 58.40 | 71.75 | 40.10 | 41.40 | 63.21 | 56.40 |

`tables/public_sub1b_metrics.csv`

注：Gated DeltaNet-H1 八列的平均为 56.46，论文所印为 56.40，以原文为准。Pythia 一行是 12-26 在真正的 fp16 下的重测；上一版套了 bf16 autocast，八项平均为 43.64。

在 lm05b 这一档，八项平均在四十多。Pythia-410M 训到 29.4B token（约 0.76 倍 lm05b 的算力）为 43.77；纯 Gated DeltaNet 的 400M 模型只用 15B token（约 0.38 倍）就到 47.26 [Yang 2024](https://doi.org/10.48550/arXiv.2412.06464)。后者的算力约为前者的一半，分数反而更高；数据（FineWeb-Edu 对 Pile）和结构都可能有贡献，这组对比分不开两者。算力再高约 8 倍（1.3B 参数、100B token），平均升到 52 至 56；同条件下，混合结构 Gated DeltaNet-H1 比 Transformer++ 高 4.15 个点 [Yang 2024](https://doi.org/10.48550/arXiv.2412.06464)，与本项目 tiny 消融里混合结构比纯注意力低 0.0086 BPB 的方向一致。Pythia-410M 训满 300B token 后，论文表 7 的零样本结果为 LAMBADA 51.6、PIQA 66.8、WinoGrande 53.7、ARC-e 52.1、ARC-c 21.3 [Biderman 2023](https://doi.org/10.48550/arXiv.2304.01373)。

### 万亿 token 档

MobileLLM-R1 论文用同一套设置重测了这些模型：常识八项零样本，MMLU 5-shot，GSM8K 8-shot，HumanEval 0-shot。

| 模型 | 参数（M） | 训练 token | ARC-e | ARC-c | BoolQ | PIQA | SIQA | HellaSwag | OBQA | WinoGrande | 八项平均 | MMLU | GSM8K | HumanEval |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Gemma-3-270M | 268 | 6T | 57.7 | 31.5 | 56.5 | 68.5 | 43.1 | 41.4 | 34.6 | 53.9 | 48.4 | 26.5 | 1.1 | 3.1 |
| SmolLM2-360M | 362 | 4T | 67.9 | 42.0 | 63.4 | 72.1 | 44.7 | 56.2 | 47.4 | 59.0 | 56.6 | 24.7 | 5.0 | 0.0 |
| MobileLLM-R1-360M | 359 | 4.2T | 59.8 | 36.0 | 65.9 | 68.3 | 45.0 | 42.7 | 34.4 | 53.5 | 50.7 | 26.8 | 39.4 | 32.9 |
| Qwen2.5-0.5B | 494 | 18T | 63.3 | 36.1 | 56.9 | 69.4 | 44.6 | 50.7 | 40.7 | 56.1 | 52.2 | 47.5 | 41.8 | 28.1 |
| Qwen3-0.6B-Base | 596 | 36T | 66.2 | 40.3 | 69.4 | 69.7 | 45.5 | 52.9 | 40.7 | 57.9 | 55.3 | 52.4 | 60.9 | 30.5 |

常识类任务对 token 的回报递减。这些模型的 token 数是 lm05b 的 133 至 1,200 倍，这套八项平均只在 48 至 57 之间；Qwen3-0.6B-Base 的 token 是 SmolLM2-360M 的 9 倍，平均反而略低（55.3 对 56.6）[Zhao 2025](https://doi.org/10.48550/arXiv.2509.24945)。MMLU 选择题口径分成两段。270M 至 360M 的模型训到 4T 至 6T token 仍在 25 上下，接近四选一的随机水平；Qwen2.5-0.5B 和 Qwen3-0.6B-Base 为 47.5 和 52.4 [Zhao 2025](https://doi.org/10.48550/arXiv.2509.24945)，与它们自己报告的 47.5 和 52.81 一致 [Qwen 2024](https://doi.org/10.48550/arXiv.2412.15115) [Yang 2025](https://doi.org/10.48550/arXiv.2505.09388)。这项分数出现得晚：SmolLM2-1.7B 的选择题口径 MMLU 在前 6T token 结束时只有 29.62，到 11T token、学习率衰减段结束时才到 48.87 [Ben Allal 2025](https://doi.org/10.48550/arXiv.2502.02737)。数学和代码取决于数据是否定向：同为约 360M、约 4T token，MobileLLM-R1-360M 的 GSM8K 为 39.4，SmolLM2-360M 为 5.0 [Zhao 2025](https://doi.org/10.48550/arXiv.2509.24945)；混合结构的 Falcon-H1-0.5B 报告 GSM8K 60.20（5-shot）[Zuo 2025](https://doi.org/10.48550/arXiv.2507.22448)。

### 评测口径

Alfa 1 报告用自己的一套评测重测了同级模型：

| 模型 | 训练 token | MMLU | GSM8K | HumanEval | HellaSwag |
|---|---|---|---|---|---|
| Alfa 1 | 80B | 30.9 | 5.4 | 5.5 | 34.0 |
| Pythia-410M | 300B | 29.5 | 1.9 | 1.2 | 39.5 |
| Qwen1.5-0.5B | 3T | 31.4 | 17.9 | 12.2 | 48.0 |
| SmolLM2-360M | 4T | 36.9 | 5.0 | 0.0 | 53.5 |
| Qwen2.5-0.5B | 18T | 35.3 | 36.3 | 28.7 | 49.5 |
| Qwen3-0.6B | 36T | 35.2 | 39.1 | 20.7 | 46.5 |

同一模型在不同报告里差得很大。Qwen3-0.6B 的 MMLU 在自家报告为 52.81，在 MobileLLM-R1 的重测为 52.4，在 Alfa 1 的评测只有 35.2；SmolLM2-360M 方向相反，24.7 对 36.9 [Yang 2025](https://doi.org/10.48550/arXiv.2505.09388) [Zhao 2025](https://doi.org/10.48550/arXiv.2509.24945) [Legaz-Aparicio 2026](https://doi.org/10.48550/arXiv.2612.14880)。Alfa 1 是与 lm05b 最像的公开案例：520M 参数、80B token、西英双语、从零训练。在它自己的评测里，MMLU 30.9、GSM8K 5.4、HumanEval 5.5、HellaSwag 34.0，四项都低于三个 Qwen，HellaSwag 也低于训练了 300B token 的 Pythia-410M（39.5）[Legaz-Aparicio 2026](https://doi.org/10.48550/arXiv.2612.14880)。这份报告是 2026 年 12 月的预印本。

## 对 lm05b 的含义

该比的是同算力档。阶段 1 结束时（24B token，约 7.6e+19 FLOPs）与 Pythia step14000（约 7.2e+19）算力几乎相同，可以直接比：八项平均以 43.77 为门槛，文本 BPB 以本项目 fp16、每篇 32 KB 上限的测量为门槛（英文网页 0.9439、代码 1.0725、数学 0.9848）。纯 Gated DeltaNet 用约一半的算力已到 47.26，按现有证据，这个门槛有望越过。

不该期待的是产品模型的 MMLU、GSM8K 和 HumanEval。30B token 时这几项预计接近随机或接近 0：Alfa 1 用 80B token 也只有 30.9、5.4、5.5。要提高它们，要靠更多 token 和定向数据，可以从阶段 1 保留的检查点接着训。

研究型对照（Pythia、Gated DeltaNet）只用英文数据，lm05b 混有相当比例的中文，在这些英文基准上可能吃亏一些，这也是阶段 1 英文比例要权衡的地方。

落到做法上有两条。一是在评测汇总里加上这套八项平均（现有完形结果已够计算），阶段 1 结束时与 Pythia step14000 的 43.77 直接比。二是在阶段 1 与退火之间，用同一套脚本补测 SmolLM2-360M、Qwen2.5-0.5B 和 Qwen3-0.6B-Base，作为同一口径下的上限参照；按 Pythia step14000 的实测耗时，每个模型约 19 分钟一张卡，训练期间不测。

Coverage：Gated DeltaNet 主表与 Pythia 表 7 的数字来自 ar5iv 网页的自动摘要，Qwen3.5-0.8B-Base 的结构来自其模型页的自动摘要，都不是原文本身，复用某个数字前请对照原文；其余数字取自论文原文，Qwen 两份报告与 MobileLLM-R1 读的是按查询返回的原文片段。Falcon-H1 的 0.5B 结果表没有读到，只用了正文里的数字；8 篇论文的 DOI 都由 DataCite 登记，撤稿状态没有查到。
