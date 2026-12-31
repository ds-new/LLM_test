# 红队报告 rt_data_eval：lm05b 的数据与评测有效性

- 审查时间：2026-12-26 20:40 之后（北京时间）。只读审查了代码副本 /home/claude/lm05b、上传包 results 与 docs，以及 /home/claude/results 下的公开基线复核。
- 数字来源分三类：
  - 所引文件里的原值；
  - 我在云端容器里用 Python 对这些文件算出的值（如标准误、FLOPs、批次复原）；
  - 公开论文和数据卡，正文中附链接。
- 标"推测"的是推断，没有在实例上核实。
- 没有使用任何远程设备工具，所以凡是需要实例上事实才能判断的，都写在"如何验证"里。

---

## 1. 完形门槛 43.77 单靠数据选择就能越过，"同算力质量领先"无法归因于方法

- **严重度：高；可能性：高**

**证据**

- 公开的 Gated DeltaNet 400M 消融：15B token、FineWeb-Edu，八项平均 47.26。最差的消融变体（naive delta rule）也有 45.12，都高于 43.77（[GDN 论文附录 B.2 表 S.1](https://arxiv.org/html/2412.06464v3)）。项目自己也写过"说明 43.77 不算高"（agents/reports/2026-12-26_0000.md:125）。
- FineWeb 论文：FineWeb-Edu 在 MMLU、ARC、OpenBookQA 上显著领先所有公开网页数据集，对比名单里有 The Pile；ARC 从 46% 升到 57%（[Penedo 等 2024](https://arxiv.org/html/2406.17557v2)）。
- lm05b 阶段 1 的约 13.0B 英文网页 token 全部来自 FineWeb-Edu（tables/stage1_mix_switch.csv），和 GDN 400M 的 15B 是同一量级。
- Pythia-410M 用 2020 年的 Pile 训练。按其"余弦降到峰值 10%、预热 1%"的设定计算，step14000 时学习率仍是峰值的 0.983 倍，只是 300B 计划的一个中途快照。阶段 1 末的 lm05b 同样没有退火，所以这一点在 24B 的比较里两边对等；但它说明 Pythia 是一个偏弱的参照，"领先 Pythia"本身的信息量很小。
- 方案原定的"可验证目标"是"在同等计算下优于调好学习率的 AdamW 对照和 dense 对照"（docs/训练方案.pdf 第 18 页），即同数据对照。现在的核心目标换成了跨数据集比较 Pythia。
- 团队认为完形"更公平"，理由是"两边都不是训练数据"（agents/reports/2026-12-26_1730.md:62）。这一点从未验证，见第 3 条。

**为什么是问题**

- lm05b 和 Pythia 之间同时变了数据（FineWeb-Edu 对 Pile）、分词器、结构、优化器、调度和上下文长度。
- FineWeb-Edu 的教育分类器偏好的正是 ARC、OBQA、HellaSwag 这类知识和常识内容，所以领先中有多少来自数据、多少来自"最新技术"拆不开。
- 也存在反方向的混杂：LAMBADA 取自小说，Pile 有书籍子集，而 FineWeb-Edu 几乎没有小说（推测：lm05b 的 LAMBADA 可能吃亏）。
- 结论：过了门槛，也只说明"FineWeb-Edu 训练的模型胜过 Pile 训练的模型"，这是已知结论。

**如何验证**

- 用同数据、同规模的公开对照：allenai/DataDecide-fineweb-edu-530M（[模型页](https://huggingface.co/allenai/DataDecide-fineweb-edu-530M)）。
  - 它是 OLMo 式 dense 模型，530M，FineWeb-Edu，53B token，3 个种子；卡片说中间检查点"上传中"。
  - 先在实例上经 hf-mirror 用 `HfApi().list_repo_refs("allenai/DataDecide-fineweb-edu-530M")` 列出 revision，确认是否有 15–35B token 附近的检查点。
  - 若有，按 FLOPs 对齐后用同一个 scripts/eval_model.sh 跑八项完形和 bpb_text。
- 阶段 1 结束后，按任务列出"lm05b 减 Pythia"。如果领先集中在 ARC-e、HellaSwag、PIQA，而 LAMBADA 落后，就符合"数据效应"。

**建议**

- 把"同算力质量领先"的参照改为同数据对照：DataDecide FineWeb-Edu 530M 在 FLOPs 对齐处的检查点，3 个种子取均值和标准差。Pythia 只作历史参照。
- 或者把结论改写为"同算力下优于 Pile 训练的 Pythia-410M"，不归因于结构或优化器。
- 结构和优化器的因果证据目前只有 tiny（72.5M、1B token）消融 a1、a2，引用时要标明这个规模。
- 【需用户批准：改目标；预算只多评测，约 2–3 GPU·时外加下载】

---

## 2. 门槛没有噪声余量：8 项里 4 项接近随机，BoolQ 偏置就能挪动均值约 1 分，计划还要用同一测试集做中途决策

- **严重度：高；可能性：中**

**证据**

- 抽样噪声（按 tables/pythia410m_baseline.csv 中"21:22 fp16 no autocast"一次的 stderr 计算）：
  - step14000 八项均值 43.77 的抽样标准误为 0.361 分；
  - 两个独立模型之差的标准误为 0.511 分，单侧 95% 需要领先约 0.84 分。逐题配对后会小一些，但还没算训练种子的方差。
- 四项离随机或多数类基线很近：

  | 任务 | step14000 | 基线 | 差距 |
  |---|---|---|---|
  | WinoGrande | 51.70 | 随机 50 | 高 1.70 |
  | ARC-c（acc_norm） | 22.10 | 随机 25 | 低 2.90 |
  | SIQA | 37.05 | 随机 33.3 | 高 3.72 |
  | BoolQ | 53.85 | 全答 yes 62.17 | 低 8.32 |

  BoolQ 的基线是 dev 集多数类（[Clark 等 2019](https://ar5iv.labs.arxiv.org/html/1905.10044)）。PolyPythias 也报告 ARC-c、WinoGrande 在 410M 及以下的模型上"与随机无异"（[van der Wal 等 2025](https://arxiv.org/html/2503.09543v2)）。
- BoolQ 偏置：一个模型的 yes/no 偏置只要变成"总答 yes"，BoolQ 就加 8.32 分，八项均值加 1.04 分，超过上面的显著性余量。
- Pythia 自身从 step14000 到 step19000：
  - 八项均值涨 0.66，其中 LAMBADA 和 HellaSwag 合计贡献 0.70，其余六项合计 −0.04；
  - WinoGrande −0.87、BoolQ −0.76，z 分别为 −0.44、−0.62，都在噪声内。
- 目标只写"高于 43.77"，没有余量要求；而方案对消融的要求是"超过 2σ 才算数"（训练方案.pdf 第 8 页）。
- 团队建议第 6000 步就跑完形，并"等完形结果再定"是否继续提高英文比例（agents/reports/2026-12-26_1730.md:66、68），等于用门槛测试集做中途决策。
- 八项均值没有写进代码，PIQA 用的指标前后不一：18:55 的门槛用 acc_norm（agents/decisions.md:57），定稿用 acc（tables/public_sub1b_metrics.csv）。step14000 上两者相差 1.52 分，折合均值 0.19 分。

**为什么是问题**

- 如果 lm05b 落在门槛附近约 ±1.5 分内，"过或不过"主要由抽样噪声和 BoolQ、WinoGrande 的偏置决定。
- 用同一批题目做中途决策，再拿这批题目判终点，终点结果会偏乐观（选择偏差）。

**如何验证**

- 让 lm_eval_wrapper 保存逐题的对错。目前 run_suite 只拿 samples 算 proxy，不落盘（lm_eval_wrapper.py:211–217）。
- 对 lm05b 和 Pythia 做逐题配对 bootstrap，求八项均值之差的 95% 区间。
- 另报去掉 BoolQ 的七项均值，以及 BoolQ 上答"yes"的比例。
- 用 DataDecide 的 3 个种子估计同一步的种子标准差。

**建议**

- 在看到 lm05b 结果之前写死通过规则，例如同时满足：
  - 领先 ≥1.0 分；
  - 配对 bootstrap 95% 下界 >0；
  - 去掉 BoolQ 仍然成立；
  - 在官方 lm-eval CLI 路径下也成立（见第 8 条）。
- 把连续指标（gold_bpb、correct_prob_per_char，wrapper 已经在算）列为主读数。
- 中途决策只用门槛之外的任务（如 OBQA、MMLU continuation），或者把每个任务按 doc_id 奇偶分成 dev/test 两半，中途只看 dev。
- 在脚本里固定八项均值所用的指标键。
- 【需用户批准：改目标；加预算极小】

---

## 3. 没做任何基准去污染（方案要求在冻结分片前补做），而 HellaSwag 的正确结尾就是 WikiHow 原文

- **严重度：高；可能性：中**

**证据**

- 方案写明"仓库没有实现跨来源 MinHash 和针对 CMMLU、C-Eval 的 n-gram 去污染，这两步……在冻结分片前补做"，风险第 5 条是"基准污染：冻结分片前补做 n-gram 去污染"（训练方案.pdf 第 7、19 页）。
- 实际没有做：在 agents/、REPORT.md、lm05b/ 中 grep "污染/decontam/minhash/13-gram/去重"，只命中 summarize_runs.py 里一个无关的 dedup 变量。阶段 1 已于 12-26 00:22 用未去污染的分片开训（agents/decisions.md:91）。
- 上游数据的去污染情况：
  - FineWeb 没有对 MMLU、ARC、HellaSwag 去污染（[Penedo 等 2024](https://arxiv.org/html/2406.17557v2)）；
  - code 语料和中文语料的数据卡都没有提到去污染（[opc-fineweb-code-corpus](https://www.huggingface.co/datasets/OpenCoder-LLM/opc-fineweb-code-corpus/blob/main/README.md?code=true)、[Fineweb-Edu-Chinese-V2.1](https://huggingface.co/datasets/opencsg/Fineweb-Edu-Chinese-V2.1)）；
  - 只有 FineMath 对 GSM8K、MATH、MMLU、ARC 做过 13-gram 去污染（[FineMath 卡](https://huggingface.co/datasets/HuggingFaceTB/finemath)）。
- HellaSwag 验证集 10K 题中有 6.8K 来自 WikiHow，正确结尾就是抓取下来的 WikiHow 后续段落（[Zellers 等 2019](https://arxiv.org/pdf/1905.07830v1.pdf) 表 1、§4.2）。WikiHow 这类操作指南正是 FineWeb-Edu 分类器偏好的页面（推测）。

**为什么是问题**

- 见过题面或正确结尾会直接抬高 likelihood 打分的准确率，这与能力无关。
- lm05b（教育网页、维基）和 Pythia（Pile）受污染的程度不对称，方向未知；HellaSwag 偏向 lm05b 的可能性更大（推测）。
- 这会给第 1 条再叠加一层混杂。

**如何验证（纯 CPU，可在训练期间 nice 19 运行）**

1. 从实例缓存中取八项及 OBQA、MMLU 的题面和正确选项文本。缓存位置是 HF_HOME=/root/autodl-tmp/hf_home 和 /root/autodl-tmp/eval_data，已验证可以离线加载（agents/decisions.md:50）。
2. 用 lm05b 的分词器编码，得到 13-gram 哈希集合。
3. 对 /root/autodl-tmp/data/tok/*/part_*/train_*.bin（uint16 memmap）用 numpy 计算滚动 13-gram 哈希，再用 np.isin 查集合。粗估每 2.5 亿 token 的分片约半分钟，约 200 亿 token 合计单核 0.5–1 小时。
4. 按任务、按数据源报告"至少命中一个 13-gram 的题目比例"，HellaSwag 的 WikiHow 子集单列。
5. 用第 2 条保存的逐题结果，比较干净子集与命中子集的准确率。

**建议**

- 现在就跑扫描。如果发现污染，两个模型都报"干净子集"分数，不需要重训。
- 退火开始前（约 12-29 22:30）把命中的文档从退火切片中剔除，代价小。阶段 1 分片已在使用，中途改动需要用户批准。
- 同一扫描器可以顺便完成第 4 条的近重复检查。
- 【扫描属于方案既定步骤；改退火数据需用户批准：改配置】

---

## 4. 文本 BPB 门槛已无判别力；验证集与训练数据同源，同源精确重复已排除，近重复和跨源重复从未检查

- **严重度：中；可能性：高**

**证据**

- 门槛已无判别力：第 4000 步（4.19B token）时，英文网页、代码、数学已分别比 24B 的门槛低 0.040、0.066、0.106（tables/early_compare_step4000.csv）。团队已承认门槛"偏松"（agents/decisions.md:110；REPORT.md:160），但核心目标里仍列着这三个 BPB 门槛。

- 验证集的切分方式（追到代码）：
  - 每个主数据源第 0 批第 0 组，也就是第一个文件，前 val_docs=5000 篇写入 val_00000.bin，并在训练分片中被 `continue` 跳过（prepare.py:61、73–78；fetch.py:475）。
  - 高分切片跳过这个文件（fetch.py:476–478），加载器只读 meta["train"]（loader.py:32）。
  - 结论：同源同文档进入训练的路径在代码上不存在。

- 未检查的部分：
  - **跨快照近重复**：FineWeb 只做了逐快照去重，全局 MinHash 会把约 20T token 压到约 4T（[Penedo 等 2024](https://arxiv.org/html/2406.17557v2)），说明同一页面在其它快照里通常有多份近重复。
  - **跨源重复**：code 语料同样出自 FineWeb，和 en_web 用同一套正文抽取（[code 卡](https://www.huggingface.co/datasets/OpenCoder-LLM/opc-fineweb-code-corpus/blob/main/README.md?code=true)），同一页面在两个源里的文本会完全一致。
  - **分词器样本**：英文只取了 000_00000 的前 6 亿字符，数学只取了 train-00000 的前 1.5 亿字符（logs/data_main.log:3、34、59、62），都包含验证文档。英文和数学的 bytes/token 审计也落在这些文档上：train_tokenizer.py:88 取"最后一个文件"，而当时只有一个文件。

- 泄漏粗估（推测）：
  - 训练子集占上游语料的比例：英文 0.49%、代码 3.55%、中文 0.57%。
  - 假设每篇验证文档在上游另有 k=4 份近重复，它在训练中有近重复的概率约为：英文 1.9%、代码 13.5%、中文 2.3%。代码一项的前提是 code 语料没做跨快照去重，未核实。

- 验证集大小可能不足：REPORT.md:130、141 称"每个领域 4,194,304 个留出 token"。按分词器审计里每篇文档的 token 数推算，5000 篇代码约 2.64M token，中文维基约 1.41M token，可能不足 4,194,304（推测：审计文件不是验证文件）。evaluate_bpb 遇到这种情况会静默地少评（loader.py:174 取 min）。

**为什么是问题**

- 这些验证集对 lm05b 是同分布的留出集，对 Pythia 则是领域外文本，所以 BPB 领先主要反映领域匹配。
- 近重复泄漏会再给 lm05b 额外加分，代码一域可能不小。
- 一道必过的门槛不能当作"质量领先"的证据。

**如何验证**

1. 精确重复：把各源的 val_00000.bin 和训练分片在 id 0 处切成文档，对 token 序列求哈希，做源内和跨源求交。
2. 近重复：用第 3 条的 13-gram 扫描器，统计每篇验证文档的 13-gram 在训练分片中的命中比例，命中率 >50% 记为泄漏。
3. 验证集大小：
   ```
   python -c "import json;[print(d, json.load(open(f'/root/autodl-tmp/data/tok/{d}/meta.json'))['val_tokens']) for d in ['fineweb_edu','zh_fineweb_edu','code','finemath','wiki']]"
   ```

**建议**

- 从目标中删去这三个"通过/不通过"的 BPB 门槛，或改成对称比较，同时测三类文本：
  - lm05b 的主场，即现有验证集；
  - Pythia 的主场，即 Pile 风格的文本；
  - 一个两边都没见过的中性集，例如 Paloma 的子集，或 20231101 之后新建的维基条目（可得性待核实）。
- 现有验证集只用于训练监控；剔除泄漏文档后重算 bpb_text，只需评测。
- 改正"4,194,304 token"的表述。
- 【需用户批准：改目标】

---

## 5. 中文没有任何门槛，配比被纯英文门槛牵着走；训练 loss 还会出现与能力无关的跳变（回应"是否继续变换配比"）

- **严重度：中；可能性：高**

**证据**

- 换配比时的书面理由：
  - "中文网页 BPB 会比原计划差一些，但中文不在门槛里"；
  - "中文能力会弱一些，这是这次取舍的代价"；
  - 英文比例上限"约 0.66"。
  
  （agents/reports/2026-12-26_0630.md:36、41、45）。阶段 1 的中文合计从 6.0B 降到 3.76B（stage1_mix_switch.csv）。
- 阶段 1 结束时没有任何中文下游评测。方案的中文下游只有 cmmlu 和 ceval-valid（训练方案.pdf 第 8 页），都是选择题，0.5B 规模下接近随机。
- 第 1497 步 loss"骤降"的重算（用 REPORT.md §10 给出的各域每 token loss）：

  | 假设 | 预测跳变 |
  |---|---|
  | 维基按中文维基 3.76 计 | −0.1515 |
  | 维基 2/3 是英文（第 6 条） | −0.1365 |
  | 实测原始值 | −0.127 |
  | 实测去趋势后 | −0.091（REPORT.md:137） |

  这一跳几乎全是配比算术。剩下 0.04–0.05 nats 的残差说明，"各源第一个文件的前 5000 篇"不能完全代表训练流（推测）。
- 按磁盘量推算第二遍开始的位置（阶段 1 共 22,889 步）：英文约第 11,331 步，代码约第 12,099 步，中文约第 18,368 步。到时训练 loss 还会因为"数据见过"再降一次。
- 退火配比没有随之调整：退火中英文网页加英文维基约占 0.379，而阶段 1 换配比后约为 0.583（anneal_mix.yaml）。

**为什么是问题**

- 训练 loss 是按配比加权的平均，权重移向每 token loss 低的领域，loss 就会机械地下降。
- 门槛全是英文，所以继续提高英文比例一定"看起来更好"，中文的损失却没有任何指标记录，这是典型的指标牵引。
- 继续提高英文还会加重重复：现在英文读 2.05 遍，比例到 0.66 时约 2.5 遍。

**如何验证**

- 离线重建各源的训练 loss：每一步各源的序列数由 `np.random.default_rng([1234, 7919, step]).multinomial(256, w)` 唯一确定（loader.py:104–105；种子见 configs/train/a800x2_stage1.yaml）。拿它对每 10 步记录的 train/loss 做回归，即可得到各源训练 loss，再与验证集换算的值对照。也可以改代码按 slot 直接记录，重启后生效。
- 中文评测：先用 `lm_eval --tasks list | grep -E "xstorycloze_zh|xcopa_zh|xwinograd_zh"` 确认任务可用，再对第 4000、6000 步的权重跑这三项，建立中文曲线。

**建议**

- 为"中英混合"补一条中文判据：
  - 中文网页 BPB 和中文维基 BPB 设预注册下限；
  - 跟踪 xstorycloze_zh、xcopa_zh、xwinograd_zh 的趋势。
- 以后配比变更只看各领域验证 BPB 和下游指标，不看训练 loss。第 11.3k、12.1k、18.4k 步附近的下降要事先说明。
- 如果还要更多英文，下载 sample/100BT 中未用的文件（140 个只用了 10 个，每个约 2.15 GB 原始数据、约 0.79B token），在检查点处作为新源（如 en_web_edu2）加入，不要让同一批文档读到 2.5 遍。
- 【需用户批准：改目标（中文判据）、改配置（新源）；只占 CPU 和网络，加预算极小】

---

## 6. "维基"源约 2/3 是英文维基，验证集却只有中文：配比账、报告和换配比的依据都被误标

- **严重度：中；可能性：高**（含英文是代码事实，2/3 是估算）

**证据**

- 维基源确实含英文：
  - 抓取命令是 `--path 20231101.zh --path 20231101.en`（scripts/prepare_data.sh:90），文件按轮询交错（fetch.py:183–185）；
  - 代码 README 也写了"20231101.zh 和 .en"（upload_pkg/lm05b_hybrid_pretrain/README.md:102）。
- 但报告和项目概况都把它叫作"中文维基"，BPB 表里标为"维基（中文）"（REPORT.md:156）。
- 验证集取自第一个文件 20231101.zh/train-00000-of-00006，因此全是中文（prepare.py:61）。
- 英文占比估算（推测）：
  - 第 0 批的预算是 5e9 字节，装入中文 6 个文件共 1722 MB、英文前 10 个文件共 2951 MB，可能还有第 11 个英文文件。文件大小取自 HF 目录页。
  - 20231101.zh 的 num_bytes 是 2.79 GB（[README](https://huggingface.co/datasets/wikimedia/wikipedia/blob/main/README.md)），按 3.91 bytes/token 最多约 0.713B token。
  - wiki 在盘共 2.102B token（agents/decisions.md:85），所以英文 ≥1.389B，占 ≥66%。
  - 用英文文件大小交叉推算，合计约 1.99B，量级一致。
  - 由此推出阶段 1 实际英文约占 57.6%（报告写 54.2%），中文约 17.4%。
- 旁证：如果维基按中文 3.76 计，旧配比预测的训练 loss 是 3.279，比实测 3.2373 高 0.042；如果维基 2/3 是英文（取英文网页的 3.01），预测为 3.239，与实测几乎一致。

**为什么是问题**

- 维基训练流的大部分没有验证集监控，"维基"曲线只反映 zh 第一个文件里最早条目的 5000 篇。
- 06:31 把维基权重从 0.08 降到 0.05，砍掉的多半是英文，部分抵消了"提高英文"的意图。
- 英中比例的账算错，会误导下一次配比讨论，也会误导分词器结论：分词器样本里的"中文维基 8%"确实只有中文，与训练源不一致。

**如何验证**

- 查 wiki 源的文件列表：
  ```
  python -c "import json;m=json.load(open('/root/autodl-tmp/data/tok/wiki/meta.json'));print(len(m['inputs']), m['inputs'])"
  ```
- 从 wiki 训练分片随机抽 2000 个窗口解码，按 CJK 字符比例估算英文 token 的占比。

**建议**

- 立即更正报告和配比表（文档修正，不需要批准）。
- 从未用过的英文文件（如 train-00040-of-00041）取 5000 篇，新增一个英文维基验证源；可以离线用 lm05b.eval.bpb 对现有检查点补测。
- 维基源是否只保留中文，由用户决定。
- 【改配置需用户批准】

---

## 7. 退火英文高分切片约 78% 与阶段 1 英文是同一批文档，这些文档总共约读 4 遍；数据闸门看不到跨阶段和子集重复

- **严重度：中；可能性：高**

**证据**

- 高分切片和主数据来自同一批下载文件（fetch.py:471–486；方案第 7 页写"退火切片从同一批原始文件按质量分筛出"）。anneal_mix.yaml:2–3 只保证切片里没有验证文档，没有保证它与阶段 1 不重叠。
- 按 fetch.py 的批次逻辑和日志复原的文件归属：

  | 数据 | 文件 | 预测量 | 核对 |
  |---|---|---|---|
  | 主数据 | 000_00000、01、03–08，共 8 个 | 6.336B | 在盘 6.331B |
  | 高分切片 | 01–09，共 9 个 | 0.990B | 由退火 0.30×6e9÷1.81 反推为 0.994B |

  000_00002 只供切片使用：abl 遍第 0 批结束时主数据已经满额，日志里紧接着只为切片下载了它（logs/data_main.log:113–118）。
- 重叠的文件是 9 个中的 7 个，占 77.8%。这些文档阶段 1 读 2.05 遍，退火再读 1.81 遍，期望 3.86 遍：
  - 78% 读 4 遍；
  - 18% 读 3 遍；
  - 4% 读 5 遍。
- check_data 只按单个源计算轮数（check_data.py:31–39），所以闸门报"英文高分 1.81 轮"并通过（agents/reports/2026-12-25_1805.md:43；2026-12-26_0630.md:23）。
- 其他高分切片：
  - 数学高分切片 finemath4 同样是阶段 1 数学文档的子集，合计约 0.89 + 1.48 ≈ 2.4 遍，尚可；
  - 中文高分来自独立的 4_5 目录，不重叠。

**为什么是问题**

- 数据受限缩放的结论是重复 4 遍以内损失变化可忽略（[Muennighoff 等 2023](https://arxiv.org/abs/2305.16264)）。这里正好压在上限，而且集中在学习率降到 0 的退火段，记忆效应在这一段最强。
- 更重要的是丢掉了"用新鲜高质量数据退火"的收益：sample/100BT 的 140 个文件只用了 10 个。
- 退火期间训练 loss 的下降会混入记忆成分。

**如何验证**

- 对比 /root/autodl-tmp/data/tok/fineweb_edu/meta.json 和 fineweb_edu_score4/meta.json 的 `inputs`，预期交集是 000_00001 和 000_00003…000_00008。
- 再用文档哈希求交确认。

**建议**

- 退火开始前（约 12-29 22:30），从未用过的文件新建切片 fineweb_edu_score4_fresh，并把 en_web_edu_hq 指向它：
  - 用 `--skip_files 10`，从 000_00010 起取约 9 个文件，约 1.0B token 的 int_score≥4 文档；
  - 只对高分文档分词，耗时约 1–2 小时（CPU 和网络），占约 2 GB 磁盘。
- 给 check_data 增加跨阶段、跨子集的计数：按文件名或文档哈希，累计每篇文档在整个计划里的期望曝光次数。
- 【需用户批准：改配置（退火数据）】

---

## 8. 完形评测路径：包装器与官方 harness 有未解释的偏差，lm05b 原生路径从未完整跑过

- **严重度：中；可能性：中**

**证据**

- 包装器与官方 CLI 不一致：同一个 Pythia step143000、同为 fp16，包装器的 LAMBADA 是 0.5032，官方 lm-eval CLI 是 0.5170，相差 0.0138，约 2 个标准误，至今"仍未解释"（agents/decisions.md:72、87）。包装器给每个请求都前置 EOT（lm_eval_wrapper.py:96–102），而 HFLM 默认不加。
- lm05b 原生路径只在 tiny 检查点上跑过 `--limit 20`（agents/decisions.md:50），这些 tiny 检查点随后已删除（agents/decisions.md:51）。主模型第一次完整跑完形，要等到阶段 1 结束。
- 精度：
  - lm05b 在 bf16 autocast 下做 F.linear 得到 logits，再转 float（model.py:196–198；lm_eval_wrapper.py:68–72）；
  - Pythia 用 fp16 权重，不 autocast；
  - bf16 logits 对选择题的影响没有测过。

**为什么是问题**

- 我逐行核对过：前缀、按字符的长度归一、0-shot、2048 截断，两边完全一致，同一套代码对两个模型是对称的。
- 但这套代码让 Pythia 的 LAMBADA 比官方 harness 低 1.4 分，原因不明，说明可能存在与模型有关的系统偏差。
- 原生路径如果有 bug，要到阶段 1 结束、判门槛的那一刻才会暴露。

**如何验证**

1. 现在就在 CPU 上处理 step_00004000：缺 fla 时会走参考实现，较慢，但不占训练 GPU。先跑 `export_hf --verify`，再抽 200 个完形请求，比较原生模型和导出模型的 loglikelihood。
2. 阶段 1 结束时，对 lm05b 的 HF 导出和 Pythia step14000 都跑官方 `lm_eval --model hf`，各用保存时的精度、相同 batch，结果与包装器并列。
3. 抽查 lm05b 输出层用 fp32 计算时准确率是否变化。

**建议**

- 结论必须在包装器和官方 CLI 两条路径下都成立。
- 在脚本里固定八项均值的指标键，并预先定好 PIQA 用 acc 还是 acc_norm。
- 保存逐题输出（同第 2 条）。
- 【改评测代码，不改训练；加预算极小】

---

## 9. "同算力"口径偏向 lm05b：按项目自己的 FLOPs 公式，阶段 1 比 Pythia step14000 多用 20% 算力

- **严重度：低；可能性：高**

**证据**

- 用 lm05b/tools/flops.py 的同一口径计算（矩阵乘含输出头，注意力分数按 6·T·d_attn 计）：
  - Pythia-410M：参数 405.33M，非嵌入 302.31M，T=2048，2.4249 GFLOPs/token；
  - lm05b：3.5656 GFLOPs/token。
- 24B 节点：

  | 口径 | lm05b 阶段 1（24B） | Pythia step14000 | 比值 | 等算力的 Pythia 步数 |
  |---|---|---|---|---|
  | 同一 FLOPs 公式 | 8.557e19 | 7.120e19 | 1.202 | 约 step16827 |
  | 含嵌入的 6ND | — | — | 1.064 | 约 step14892 |

- 公开基线复核写的是"约 7.6e19 对 7.2e19，算力几乎相同"（public_baselines_sub1b.md:78），用的是 6×410M 的粗算。
- 按 Pythia 在 14000 到 19000 步之间的斜率线性插值，门槛应为 43.89（约 step14900）到 44.14（step16827），比 43.77 高 0.12–0.37 分。
- 30B 节点：lm05b 为 1.070e20 FLOPs，step19000 为 9.662e19，比值 1.107，等 FLOPs 约为 step21034。而且这里比的是"退火到 0 的 lm05b"和"学习率仍为峰值 0.966 倍的 Pythia"。

**为什么是问题**

- 算力口径没有写死，而现在取的恰好是对 lm05b 有利的一侧。
- 单看只差零点几分，但和第 2 条的噪声叠加后，在门槛附近会左右结论。

**如何验证**

- 重跑 `python -m lm05b.tools.flops configs/model/main_hybrid.yaml`，并按同一公式计算 Pythia。
- 下载 Pythia step15000 和 step17000（各 1.62 GB），用同一脚本评测，每个约 25 分钟 GPU。

**建议**

- 在目标里写明算力口径。
- 以 FLOPs 对齐的 step17000 为门槛，或同时报告 step15000 和 step17000。
- 30B 的比较注明"退火对未退火"。
- 【需用户批准：改目标措辞；加预算约 1 GPU·时】

---

## 10. 数据管线卫生：数学验证集被 3 篇异常文档主导；原始文本里的特殊 token 字符串会变成分隔符或保留 token

- **严重度：低；可能性：高**

**证据**

- 数学验证集：
  - 前 4.3 MB 中有 3 篇文档（两篇写成数字的超大数，一份重复的习题答案），占 45% 的字节、约 70% 的 token（agents/decisions.md:63；bpb_text.py:42–44）。
  - 只有 bpb_text 加了 32 KB 截断，训练期验证"保持不变"（agents/decisions.md:64）。
  - 因此图 4 的数学曲线和平均验证 BPB，相当一部分由这 3 篇决定。G1 用的验证量只有 1.05M token，只会更集中（推测）。
  - tiny 的种子差在数学上曾达 0.0485（3.49%），远高于其它领域（tables/seed_noise_tiny_a0.csv），与此相符。
- 训练流也没有防护：
  - prepare.py 只有 min_chars=32 一道过滤（prepare.py:92），没有长度上限，也没有数字比例过滤；
  - 数字按单字切分（train_tokenizer.py:24），1 MB 的数字串约是 100 万个 token；
  - 训练流里这类文档占多少，目前未知。
- 特殊 token：
  - 我在本地按 train_tokenizer.py 的同一构建方式复现：NFC、同一预分词正则、ByteLevel、同一组特殊 token，tokenizers 0.23.3。
  - 结果：`encode_batch(..., add_special_tokens=False)` 会把正文里的字面量 `<|endoftext|>` 编成 id 0（文档分隔符），把 `<think>`、`</think>` 编成保留的特殊 id。prepare.py:67 正是这样调用的。
  - 后果：正文被切成两篇（模型在 id 0 处重置状态，bpb_text 也在此处切分），而且留给 SFT/RL 的特殊 token 会先出现在网页文本里。

**为什么是问题**

- 验证指标被极少数文档左右，会让监控和 G1 这类判断失真。
- 训练流中的超长异常文档浪费 token。
- 特殊 token 污染出现频率低，但会影响后训练要用的 FIM、ChatML、think 等 token。

**如何验证**

- 对每个分片计算 `np.count_nonzero(arr==0) - meta['n_docs']`，即正文中被注入的分隔符数，并统计 id 1–31 的出现次数。
- 列出各源训练分片和验证集中大于 100 KB、或数字字符占比超过 50% 的文档，统计它们的 token 占比。

**建议**

- 按计划清理验证集，用已有检查点离线重算训练期的数学 BPB，只需评测。
- 退火切片（finemath4 和新建的英文切片）在分词前：
  - 过滤超长或高数字比例的文档；
  - 转义 `<|...|>`、`<think>` 等字面量，或改用 HF 的 `split_special_tokens=True`。
- 阶段 1 分片不必重建。
- 【改退火数据需用户批准：改配置】

---

## 总体判断

- 数据管线在"同源同文档不泄漏"这一层是对的。但核心结论的两半都站不住：文本 BPB 门槛在阶段 1 的 1/6 处就已必过；八项完形门槛 43.77 很可能单靠 FineWeb-Edu 就能越过，而且没有噪声余量、没有去污染、算力口径偏松。所以即使"达标"，也证明不了方法在同算力下领先。
- 最小改动（需用户拍板），都要在看到结果之前做：
  - 把参照换成同数据对照；
  - 写死通过规则；
  - 跑 13-gram 污染扫描；
  - 补一条中文判据。
- 退火前：用新文件替换重叠的英文高分切片，并更正"维基 = 中文"的配比账。
