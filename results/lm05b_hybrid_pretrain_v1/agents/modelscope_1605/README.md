---
license: apache-2.0
language:
- zh
- en
tasks:
- text-generation
frameworks:
- pytorch
---

# lm05b-hybrid-0.5B-base

从零预训练的 0.5B 级混合结构基座模型：Gated DeltaNet 线性注意力和全注意力按 3 : 1 交替，用中英文教育类网页、代码网页、数学网页和维基训练了约 300 亿 token。这是基座模型，没有做指令微调或对齐。

A 0.5B-class hybrid base model (Gated DeltaNet + full attention, 3 : 1) pretrained from scratch on about 30B tokens of English and Chinese educational web text, code-related web pages, math pages and Wikipedia. Base model only: no instruction tuning or alignment.

## 模型

| 项目 | 值 |
|---|---|
| 参数 | 约 5.27 亿（527.5M，词嵌入与输出层共享） |
| 层数 | 24 层：每 4 层里 3 层 Gated DeltaNet、1 层全注意力（共 18 + 6） |
| 隐藏维度 / FFN | 1024 / 3072（SwiGLU） |
| 全注意力 | 8 个 query 头、2 个 KV 头，head_dim 256；部分 RoPE（25% 维度，θ = 1e6） |
| Gated DeltaNet | 16 个头，key / value 维度 128，短卷积核 4；每步对数衰减下限 −20 |
| 词表 | 字节级 BPE，65,536（中文网页约 5.04 bytes/token，英文约 4.33） |
| 训练上下文 | 4096 |
| 权重精度 | float32 |

导出格式是 transformers 的 Qwen3.5 文本模型（`Qwen3_5ForCausalLM`）。训练时 Gated DeltaNet 的每步对数衰减 g 有一个下限（g ≥ −20），transformers 里没有这一行，由随附的 `modeling_lm05b_floor.py` 补上，所以加载时要 `trust_remote_code=True`。导出模型与训练模型的输出逐 token 核对通过（7 条验证序列，整段打分、不用缓存，没有失败项）；打分时文档前加 EOS（id 0），和训练时一致。

## 训练

- **硬件**：2 × A800 80GB；每步 1,048,576 token（序列长 4096）。
- **阶段 1**：22,889 步，约 240 亿 token。配比：英文 FineWeb-Edu 0.55、中文 FineWeb-Edu 0.15、代码网页 0.15、FineMath 0.10、维基 0.05（前 1,497 步为 0.42 / 0.25 / 0.15 / 0.10 / 0.08）。
- **退火**：5,723 步，约 60 亿 token，学习率按 1−√ 从峰值降到 0。配比：英文高质量切片（int_score ≥ 4）0.165、中文高质量切片 0.24、OpenCoder 退火代码（含合成代码）0.23、FineMath 高分切片 0.16、维基 0.205。
- **合计**：第 28,612 步，30,001,856,512 token。本仓库是第 28,612 步的权重。
- **优化器**：NorMuon（矩阵参数）与 AdamW（β2 = 0.95），cautious weight decay 0.1，峰值学习率 4e-3，预热 1,000 步后保持（WSD），梯度裁剪 1.0（ZClip）。第 7,671 步起加 z-loss 1e-4、Gated DeltaNet 衰减参数上限 620 和每步对数衰减下限 −20。

训练数据：

| 数据 | 来源 |
|---|---|
| 英文网页 | HuggingFaceFW/fineweb-edu（sample/100BT），及 int_score ≥ 4 切片 |
| 中文网页 | opencsg/Fineweb-Edu-Chinese-V2.1（3_4、4_5） |
| 代码网页 | OpenCoder-LLM/opc-fineweb-code-corpus |
| 退火代码 | OpenCoder-LLM/opc-annealing-corpus（algorithmic_corpus、synthetic_code_snippet、synthetic_qa） |
| 数学 | HuggingFaceTB/finemath（finemath-3plus），及高分切片 |
| 维基 | wikimedia/wikipedia（20231101.zh、20231101.en） |

## 评测

单位 bits/byte，越低越好。CPU、fp32，每篇文档只算前 1024 个被预测的 token；文档都来自各数据源的留出验证切分，去掉了在训练数据里有完全相同副本的文档。

**英文**（201 篇 FineWeb-Edu 验证文档）：本模型 0.8120，DataDecide-300M（300 亿 token 全英文 FineWeb-Edu）0.8117，差 +0.0003（标准误 0.0023），基本持平。

**代码、数学、中文**（每个领域 201 篇；参照模型对同一段文本用自己的分词器打分）：

| 模型 | 代码 | 数学 | 中文 |
|---|---|---|---|
| **本模型（第 28,612 步）** | **0.9991** | **0.7483** | **0.9941** |
| Pythia-410M（最终版） | 1.0080 | 0.9651 | 1.6536 |
| Pythia-410M（step14000） | 1.0794 | 1.0413 | 1.9025 |
| DataDecide-300M | 1.0422 | 1.2073 | 2.0202 |

怎么读这张表：

- 代码和数学的测试集与本模型的训练数据同源（留出切分），对参照模型不利。数学上的差距主要反映训练数据配比。
- 代码测试集是讲代码的网页，大多是文字。在其中 20 篇以代码行为主的文档上，Pythia-410M 的估计值更低（只作描述，区间含 0）。
- 中文只作描述：几个参照模型几乎没有训练过中文。
- 英文完形任务（lm-eval）的评测排在消融实验之后，结果出来后更新。

## 使用

需要 transformers 5.27.1（导出和核对时用的版本，用到 `transformers.models.qwen3_5`）。GPU 上装了 flash-linear-attention 时用它的内核，CPU 上用 PyTorch 参考实现。私有仓库要先 `modelscope login`。加载后随附代码会往 stderr 打两行 `[lm05b_floor]` 记录（开头一行、退出时一行），说明下限生效。分词器允许很长的输入，但模型只训练了 4096 的上下文。

```python
import os
os.environ["USE_HUB_KERNELS"] = "NO"

import torch
from modelscope import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

path = snapshot_download("xiaobudain111/lm05b-hybrid-0.5B-base")
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(
    path, trust_remote_code=True, dtype=torch.float32, use_kernels=False
).eval()

# 训练时文档之间用 EOS（id 0）分隔，建议在输入前加一个 EOS
ids = [tok.eos_token_id] + tok.encode("光合作用是", add_special_tokens=False)
# 核对过的是不用缓存的整段前向；用缓存（默认）生成走另一条 recurrent 路径，没有单独核对
out = model.generate(torch.tensor([ids]), max_new_tokens=64, do_sample=False, use_cache=False)
print(tok.decode(out[0][1:]))
```

## 局限

- 基座模型，没有经过指令微调和安全对齐，可能生成不准确、有偏见或不合适的内容，不适合直接面向用户使用。
- 代码：退火时代码源改为 OpenCoder 退火语料（含合成代码），非合成代码网页上的 BPB 反而升了 3–6%；写代码的能力（如 HumanEval）没有测过。
- 只训练了 4096 的上下文。

## 许可证

模型权重和随附代码采用 Apache-2.0。训练数据集各有许可条款，使用本模型时请同时遵守；例如中文数据 opencsg/Fineweb-Edu-Chinese-V2.1 的数据集卡要求遵守 OpenCSG 社区许可，商用（包括衍生品）需另行申请许可，是否适用于本模型请自行确认。

## 来源记录

- 训练检查点：第 28,612 步，`model.pt` sha256 `6b0747da39c6691cf58dc831a0be5a3b26d2f22b113a22ea47677d056c21f3f6`
- `model.safetensors` sha256 `38eae9fe292c413ff4074669aa910319c0c5c66414110f4b3ee712a97237ca9c`
- 导出记录见 `lm05b_export.json`；代码和完整实验报告将发布在 GitHub 仓库 ds-new/LLM_test（lm05b_hybrid_pretrain）。
