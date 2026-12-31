# 红队复审记录：2026-12-31 08:30 完形评测新脚本和登记方案（rt_check_0830）

- 结论：**阻断 1 条，重要 6 条，次要 10 条**。下限包装本身对实例上装的 transformers 5.27.1 有效：前向在运行时按模块里的名字调用两个内核入口，g 用关键字传入；GPU 上换成 fla，这一步发生在被包住的函数里面。问题在包装以外：from_pretrained 默认 `use_kernels=True`，主路径没有关掉它，verify 也不是按 lm-eval 的方式加载的；冒烟测试会在判据锁定前泄露分数；判据的计算代码还没写；登记过的污染检查不在计划里。
- 读实例：**08:45:30–08:56:32**（Asia/Singapore，UTC+8，以响应头 Date 为准：第一个 GET 是 Thu, 31 Dec 2026 00:45:30 GMT，最后一个是 00:56:32 GMT）。共 **49 次** contents API GET（`cache: 'no-store'`），其中 46 次 200、3 次 404（`kernels/layer/func.py`，是我猜错了路径；`models/pythia-410m/step14000/tokenizer_config.json` 和 `tokenizer.json`，这两个文件不存在，本身就是发现）。浏览器调用 17 次：1 次列标签页，1 次 API 帮助和检查已有全局变量，15 次读文件或在 REPL 里切片打印。
- 做法：只用自己写的 `rt0830_get` / `rt0830_getj`，在 JT 页面里 fetch，方法 GET，带 no-store。文本在页面里按 UTF-8 算 sha256（下文 sha16 是前 16 位）。自己的全局变量只有 `rt0830_*`。没有调用 sh2、put、getn，没有改 JT，没有写实例文件，没有用终端或 WebSocket，没有起进程，没有碰 GPU。
- 旁观：浏览器工具每次自动附带 JT 页面的截图。从截图看到，终端 2 里主智能体在 08:44:07 用已审脚本 `check_1415_ddconv.py`（30e958f3d135fe78，PID 371109）开始转换 DataDecide-300M，08:46 完成。我没有碰终端；转换结果见第二节。
- 容器里做的事：读 5 个待审文件、v3.1 部署树、decisions.md（888fcd4c44de41c4，与任务说明一致）、redteam/rt_data_eval.md 第 2、3、8、10 条、rt_osr_code_1600.md 第 3.9–3.13 节和第 5、6 节。另外跑了 `bash -n`、`py_compile`，以及三组纯 Python 假数据测试（见第三节）。也读了用户记忆里的 lm05b 条目，只用作背景，内容与 decisions.md 一致。

## 一、读到的实例文件（路径相对 /root/autodl-tmp）

| 文件 | 大小 | sha16 | 要点 |
|---|---|---|---|
| envs/lm05b/…/transformers/models/qwen3_5/modeling_qwen3_5.py | 91,851 B，2039 行 | b80d2f47135677c6 | L332/L474 两个入口带 `@use_kernel_func_from_hub_with_fallback(…, "fla")`；L542 `@use_kernel_forward_from_hub("Qwen3_5GatedDeltaNet")`；L543–550 `@use_kernelized_func(torch_recurrent…, torch_chunk…, causal_conv1d_*)`；L651 算 g（没有下限）；L654/682/702 按模块里的名字调用，`g=` 关键字 |
| envs/lm05b/…/transformers/integrations/hub_kernels.py | 37,288 B | 9f67008718621a19 | L66–67 `USE_HUB_KERNELS` 默认 YES；L97–101 fla 只用于 cuda/xpu/mlu/npu；L165–186 GDN 整层的 hub 内核只对 SM121 和 gfx1151，不包括 A800；L189–207 chunk/fused_recurrent_gated_delta_rule、RMSNormGated 映射到 kernels-community/fla（cuda，推理模式）；L273 SiLU；L591–675 回退装饰器 |
| envs/lm05b/…/transformers/modeling_utils.py | 282,567 B | df4ee2fc85397118 | L4225 取 `use_kernels`；**L4416–4424：没给时默认 True**（除非环境变量 USE_HUB_KERNELS 关掉）；L4496 `set_use_kernels` 调到 L3922 `kernelize` |
| envs/lm05b_eval/…/lm_eval/models/huggingface.py（0.4.13） | 78,180 B | 56d215b8f713d757 | L94 `add_bos_token=None`；L573–581 不并行时 `device_map={"": str(self.device)}`，也就是直接在 cuda:0 上加载；L611–617 前缀 token 取 bos，没有 bos 时取 eos；L620–625 max_length 取自模型 config；L1040–1057 tok_encode 用 `_add_special_kwargs`；L1132–1151 `_model_call` 不传 mask，autocast 默认关；L1483–1484 右填充 |
| envs/lm05b_eval/…/lm_eval/models/utils.py | — | bf4c2b9690c653f4 | L982–987：两个参数都是 None 时返回 {}，也就是按分词器自己的默认决定加不加特殊符号 |
| envs/lm05b/…/transformers/models/auto/tokenization_auto.py | 1075 行 | 5395235b202c36c5 | 映射里只有 model_type "olmo" 对应 GPTNeoXTokenizer（L268），没有叫 "OLMoTokenizer" 的类；L513–516 有一处返回 TokenizersBackend（上下文没读） |
| envs/lm05b/…/fla/ops/gated_delta_rule/chunk.py | 19,010 B | ee3729738b44f651 | 没有拒绝 fp32 的断言 |
| envs/lm05b_eval/…/lm05b_env.pth | 57 B | dcd1aa86174e8a6c | 内容是训练 venv 的 site-packages 路径。评测 venv 没有自己的 transformers |
| 两个 venv 的 site-packages 列表 | — | — | 训练 venv：transformers 5.27.1、**kernels 0.19.3**、fla 0.6.2、huggingface_hub 2.8.0、tokenizers 0.23.3；评测 venv：lm_eval 0.4.13 等，没有 transformers |
| lm05b_env.sh | 397 B | 6f860fc1272557b5 | 激活训练 venv，设 PYTHONPATH、HF_HOME，`HF_ENDPOINT` 默认 hf-mirror；**没有 HF_HUB_OFFLINE，也没有 USE_HUB_KERNELS** |
| hf_home/hub/ | — | — | 9 个数据集，加 pythia-410m、DataDecide-530M、两个 open-sci-ref 的缓存；**没有任何 kernels-community 缓存** |
| tokenizer/tokenizer_config.json、tokenizer.json | 5,200,748 B（json） | — | 类 TokenizersBackend，eos `<|endoftext|>`（id 0），pad `<|pad|>`，没有 bos；post_processor 是 TemplateProcessing，只有 [A]，不加特殊符号 |
| models/refs/datadecide-fwedu-300m_step45787/tokenizer_config.json、tokenizer.json | 3,565,402 B（json） | — | **tokenizer_class "OLMoTokenizer"**，eos `<|endoftext|>`，pad `<|padding|>`，没有 bos，没有 auto_map；post_processor 是 ByteLevel，不加特殊符号 |
| models/pythia-410m/step14000/ | — | — | **只有 config.json 和 model.safetensors，没有分词器**；分词器在 main/ |
| eval/lambada_check/float16/…/results_2026-12-25T20-04-04.585044.json | 10,112 B | — | 12-25 那次官方 CLI 的 model_args：`pretrained=…/step143000, tokenizer=…/pythia-410m/main, dtype=float16, use_kernels=false`，batch 32 |
| lm05b_agents/run_pythia_cloze_fp16.sh | 1,638 B | 8b8a2b9c3ed8576e | 包装器路径同样用 `--hf_tokenizer $M/main` |
| lm05b/lm05b/{tools/export_hf,train_utils,config,model/gdn,model/model}.py | — | 7780f78efe238a84 / 1a56e394a9050780 / 915b43eef8b31e5a / d135de36e2a4db15 / 074023a79c10a794 | 与 export_floor_0830.py 的 PINNED、与容器 v3.1 都一致 |
| exports/dd300m_step45787/config.json；dd300m_step45787.conv.log | 730 B；1,300 B | e4ec85fffcccde03；e3691675f4f6eb90 | Llama 结构，bos null，eos 50279，pad 1，float32，max_position_embeddings 2048，use_cache true，没有保存注意力实现；日志里严格加载 ok、与独立前向的差为 0、因果性 ok、负对照 13.55 nats/token |
| runs/…：anneal/ckpt、avg_last4、s1/ckpt、ab_A、ab_B、ab_A_rep 的 ckpt | — | — | 有 27500、28000、28500、28612；avg_last4 里有 DONE、meta.json、model.pt（2,109,965,267 B）；s1 有 22889；三个臂各有 ckpt/step_00023289 |
| lm05b_agents/（1267 项）、eval/ | — | — | 还没有任何 *0830* 文件，也没有 eval/cloze_0830 |

## 二、逐条发现

### 阻断

**阻断 1：主路径没有 `use_kernels=False`，verify 也不按 lm-eval 的方式加载，所以 verify 测的不是 CLI 实际要走的路径。**
- 证据：
  - transformers 5.27.1 的 from_pretrained 在没给 `use_kernels` 时默认 True（modeling_utils.py L4423–4424），加载完调用 kernelize（L4496、L3922）。
  - lm-eval 0.4.13 直接以 `device_map={"": "cuda:0"}` 加载（huggingface.py L573–581），所以 kernelize 是针对 CUDA 做的。按 hub_kernels.py 的映射，在 A800 上 chunk/fused_recurrent_gated_delta_rule、RMSNormGated、SiLU、RMSNorm、rotary 都会去找 kernels-community 的 hub 内核。
  - hf_home/hub 里没有这些内核的缓存。run 脚本设了 HF_HUB_OFFLINE=1，所以第一次加载大概率直接报错。这与 12-25 环境智能体的记录一致（“官方 lm-eval 命令行加载 Pythia 时会去 Hub 取 kernels-community/activation，离线报错，加 use_kernels=False 后正常”），12-25 那次 CLI 结果文件里的 model_args 也确实写着 `use_kernels: false`。登记的“一套设置”照现在的写法跑不起来。
  - 如果有人为了跑通而去掉离线设置，或者以后缓存里有了内核，函数级的 kernelize 就会生效。类装饰器 `use_kernelized_func`（L543–550）在类定义时拿到的是替换前的函数对象。我在容器里用假模块测过：拿着替换前引用调用的那一路不经过下限（见第三节）。kernels 0.19.3 到底是改模块里的名字，还是改被包住的对象，我没有读到它的内部实现，没法排除下限被绕过。
  - verify 用 `AutoModelForCausalLM.from_pretrained(…)` 在 CPU 上加载，再 `.to(cuda)`。这样 kernelize 只针对 CPU 做，映射里没有 CPU 项，实际什么都不换。CLI 则是在 GPU 上加载并 kernelize。两边路径不同，(c) 证明不了 CLI 的结果。
  - verify 的命令只 source 了 lm05b_env.sh：联网（HF_ENDPOINT 指向镜像），没有离线设置。
- 建议（跑任何东西之前改，写进登记的设置）：
  - 所有模型的 model_args 都加 `use_kernels=False`，环境里再设 `USE_HUB_KERNELS=NO`（L4416–4422 会据此强制关掉）。
  - verify 设 HF_HUB_OFFLINE=1 和 USE_HUB_KERNELS=NO。最好直接用 lm-eval 的 `HFLM(pretrained=…, dtype='float32', trust_remote_code=True, use_kernels=False, device='cuda:0', batch_size=32)` 构造模型，对真实序列做 (c)/(d)，并断言 `model.use_kernels is False`、类名、`config._attn_implementation`。
  - open-sci-ref 在 4.49 叠加环境里没有这个参数，传了会出 TypeError。这一点写进设置说明：唯一的例外是“4.49 环境不传 use_kernels”。

### 重要

**重要 1：判据还没锁定就会先看到分数，用户的确认也是推断出来的。**
- 08:15 第 (5) 条写的是“近似持平线……等用户，在任何分数之前定下”，08:15 第 (7) 条问了用户是否三项都取默认。用户 08:23 只说“需要使用gpu的实验继续进行”，没有回答这个问题。
- 计划允许用户在“28612 第一个完整完形结果”之前改线。但在那之前已经会有分数：冒烟测试里 28612 和 DataDecide-300M 的 arc_easy、lambada 各 200 题，lm-eval 日志会打印 acc；如果 DataDecide-300M 先跑完，它的完整分数也会先出来。这些都足以影响改线。
- 建议：
  - 在冒烟测试之前把默认线、bootstrap 细则和代码哈希一起登记，同时写明“这是默认线，用户没有明确确认”。
  - 下一条回复里明确请用户确认。
  - “第一个结果”改为“任一判据模型（28612 或 DataDecide-300M）的任何完形输出，包括冒烟”，之后再改就标为事后。
  - 冒烟测试只读 items_0830 compare 的输出，不看 lm-eval 的结果表。也可以把冒烟换成非判据组合（22889 和 DataDecide-530M step32500）。

**重要 2：verify 的通过条件能漏掉 GPU 上的错误，也证明不了下限真的起作用。**
- (c) 只要求平均 NLL 差 ≤ 1e-3，没有 logits 或逐 token 的上限。只影响少数位置的错误能通过：比如前 64 个 token 各差 0.01 nats，平均只差约 6e-4（推测）。
- (b) 关掉下限只在 CPU 上做，也没有登记通过条件。exp(−20) 约 2e-9，CPU fp32 上开不开下限几乎没有差别，(b) 很可能显示“看不出”。真正可能起作用的地方是 GPU 上 fla 的分块累加，那里恰好没有对照。
- 唯一的证据是调用计数 CALLS，它只能说明包装被调用了，不能说明 clamp 真的截到了值。而且 CLI 进程里根本没有这项证据。
- 建议：
  - GPU 上加 max |dlogit| 和逐 token |dNLL| 的上限，在看到结果前定下，例如 5e-2 和 1e-2。
  - 加 GPU 上关掉下限的描述性对照 (b′)。
  - 包装里统计被截的元素数（g < −floor），每次带下限的运行都要求大于 0；chunk 调用数要求等于 18 × 前向次数。
  - modeling 文件第一次调用时往 stderr 打一行（下限值、实际实现、截掉的个数），进程退出时打一次 CALLS 汇总。run 脚本在日志里找不到这两行时，把这次 lm05b 导出的运行判为失败。

**重要 3：参照模型的加载和分词路径没有预检，有两处已知照现在的写法跑不通。**
- (i) Pythia 的步数目录里没有分词器（step14000 只有 config.json 和 model.safetensors），run 脚本也没有 tokenizer 参数；12-25 的 CLI 和包装器用的都是 `…/pythia-410m/main`。
- (ii) DataDecide 转换件复制来的 tokenizer_config 写的是 `"tokenizer_class": "OLMoTokenizer"`，5.27.1 的映射里没有这个类名（L268 只有 model_type "olmo"）。是回退到 TokenizersBackend 还是直接报错，我没有核实。
- (iii) lm-eval 0.4.13 默认 `add_bos_token=None`，也就是按各分词器自己的默认加特殊符号，“不覆盖 BOS”不等于“不加 BOS”。我们的分词器（TemplateProcessing，不加符号，没有 bos）和 DataDecide 的（ByteLevel，没有 bos）都不会加；Pythia main/ 里的分词器我没读。
- 建议：先在 CPU 上对每个模型目录用与 CLI 完全相同的参数构造 HFLM（不跑任务），记录：
  - 分词器类和 `lm.add_bos_token`；
  - `tok_encode("The cat sat")` 与加 `add_special_tokens=False` 时的 id 是否相同；
  - 一对 `_encode_pair` 的结果；
  - `max_length`、`prefix_token_id`、`model.use_kernels`、`_attn_implementation`、dtype。

  run 脚本加一个可选的 TOKENIZER 参数，Pythia 统一用 main/。

**重要 4：判据的计算代码还不存在，取逐题结果的工具也不检查题目对齐。**
- 计划里的配对 bootstrap 没有对应脚本，没写、没审、没钉哈希。
- items_0830 `extract` 遇到缺任务、或者带 --limit 的半截运行，都照样正常退出。容器里用假数据测过：缺 lambada 时这个任务直接不出现；200/20 题的运行输出 20 位长的串，rc 0。它也不输出 doc_id 或 doc_hash，两份按 doc_id 排序的 0/1 串能不能逐题配对，只能靠默认假设。
- 建议：在第一个结果之前写好并审过 bootstrap 脚本，钉哈希，写进登记。脚本要求：
  - 8 个任务都在，题数等于全量：lambada_openai 5153、piqa 1838、hellaswag 10042、winogrande 1267、arc_easy 2376、arc_challenge 1172、social_iqa 1954、boolq 3270（标准切分）；
  - 两个模型逐题的 doc_hash 相同；
  - 逐题均值等于 results JSON 里的指标；
  - 写死 `numpy.random.default_rng(0)`、任务的遍历顺序、`np.quantile(…, 0.025, method='linear')`、以分为单位、不先四舍五入。

**重要 5：稳健性路径把两处差别混在一起，而且“结论不一致”没有定义。**
- 包装器路径同时改了两样东西：每个请求前加 EOT，以及 dtype。我们是 bf16 autocast（`amp_enabled` 对原生后端总是开），DataDecide 是保存时的 fp32。12-25 测过 bf16 的代价：Pythia LAMBADA 官方 CLI bf16 比 fp16 低 4.3 分，包装器 bf16 比 fp16 低 1.9 分。这会偏向不利于我们。
- 包装器的 `run_suite` 不保存逐题结果，所以这条路径只能算点估计，算不了 bootstrap。
- 建议：
  - 给原生后端加 fp32 选项（这是代码改动，要再审）。不加的话，就写明这条路径有 dtype 偏差。
  - 定义“一致”：两条路径按点估计落进同一档（≥0 / [−1,0) / <−1），bootstrap 只在主路径上算。
  - 包装器路径也存逐题结果，或者明说不存。

**重要 6：登记过的完形污染检查不在计划里。**
- 12-28 08:41 第 5 项（近重复和完形污染检查）和 12-31 08:15 第 (5) 条的顺序（“然后是近重复和完形污染检查、GPU 上的完形……”）都把它排在 GPU 完形前面。
- rt_data_eval 第 3 条指出 HellaSwag 约 6.8K 题的正确结尾就是 WikiHow 原文。
- 计划没有提这项检查，也没登记污染对判定有什么影响。
- 建议：在第一个结果之前登记：
  - 方法：13-gram，对我们的训练分片；DataDecide 同源 FineWeb-Edu 的情况作为说明；
  - 报告什么：每个任务命中题的比例，干净子集上的 8 项均值和判定；
  - 规则：干净子集上的判定与全量不同，就写“对污染敏感”。

  检查只用 CPU，可以与 GPU 完形并行跑。

### 次要

1. **run_cloze_0830.sh 的几个细节。**
   - rc 为 0 后不检查 results JSON 和 9 个 samples 文件是否齐全。07:20 红队对去重包装的要求是“rc 0 且 JSON 非空”。
   - GPU 忙而被拒时，`NAME.gpu.txt` 已经写下了，同名就不能再跑（假数据测试 e3–e5 都留下了这个文件）。
   - `python -m lm_eval` 会把当前目录放进 sys.path；如果在 lm05b_agents（1267 个文件）里运行，有被同名模块遮住的风险。先 cd 到干净目录，或者用 -I。
   - M 路径没校验，含单引号会让 `python3 -c` 那行失效。
   - 没有剩余空间检查。
   - relay busy 的退出码是 0 空闲、1 忙、2 未知。脚本在 1 或 2 时只要没有训练进程就继续，这是有意的，前面的显存和进程检查已经兜住了。但 `procs` 本身出错时输出为空，会被当成“没有训练进程”。
2. **verify 的几个细节。**
   - 没有 GPU 空闲检查；不记录 `_attn_implementation` 和 dtype。
   - 分词往返用的是 `add_special_tokens=False`，lm-eval 用分词器默认。对我们的分词器两者结果相同，但应该测 lm-eval 实际走的那条路径。
   - native 在 GPU 循环里又在 CPU 上算了一遍，慢但无害。
3. **max_length 不一致。** 我们的导出是 4096（max(max_seq_len, 4096)），DataDecide 和 Pythia 是 2048。这 9 个任务都远短于 2048，结果不受影响。建议统一传 `max_length=2048`，或者核对日志里没有截断警告。
4. **GPU 上的精度不完全对称。** 我们的 GDN 在 GPU 上走 fla 的 Triton 内核（fp32 输入，点积可能用 TF32，推测），参照模型是纯 fp32。影响很小，报告里写一句；verify 的 (c) 和冒烟测试会把它量出来。
5. **冒烟测试没有登记通过条件。** 没定容差（rt_osr E13 建议 fp32 约 1e-4；有 TF32 时我建议 1e-3）、允许几个对错翻转、不通过时怎么办（比如所有模型都改用 batch 1）。`compare` 只比两边都有的题，缺任务也不报错。
6. **磁盘。**
   - 账面：10.7 GB，减去 DataDecide-300M 转换已占的 1.5 GB，再减 28612 导出 2.1 GB，再减一份轮换的 2.4 GB，最低约剩 4.7 GB。lm-eval 带 --log_samples 每次全量约 50–100 MB（推测），约 17 次合计 1–1.5 GB。够用，但两个脚本都没有剩余空间守卫，contents API 也读不到剩余空间。
   - verify_0830.json 和 lm05b_export.json 都放在导出目录里，删导出就把核对证据一起删了。删之前拷到 eval/cloze_0830/。
   - 删除前核对目录身份：lm05b_export.json 或 SOURCE.json 的来源、导出脚本路径；只允许删 /root/autodl-tmp/exports/ 下面的东西。
   - 导出中途失败会留下 2 GB 的 .tmp（脚本会拒绝重跑，这是好事），要手动清理。
7. **decisions 里登记过、计划没提到的事。**
   - Pythia step19000：12-26 00:08 写过“全程 30B 对 step19000 44.43”，它就在盘上，08:15 却把它列为可删。
   - FLOPs 对齐的附录（08:41 第 1 项）用哪个检查点。
   - 08:41 的“领先约 1 分”在 16:01 第 (1) 条里改为“只作为数字报告”，仍要报告。
   - 08:41 的说明“参照检查点处在恒定或上升的学习率阶段，我们的模型已经退火”要写在每个比较旁边。DataDecide-300M 最终版是完整计划，530M step32500 和 open-sci-ref iter8000 不是。
   - 12-26 的 Pythia 数字（包装器 fp16）不能与这次 CLI fp32 的数字混在一起比。
8. **判据的写法。**
   - 单位、是否先四舍五入要写明。
   - 按逐题配对的粗算，8 项均值差的标准误约 0.4 分（推测，假设约 30% 题目两模型对错不一致），2.5% 分位约为点估计减 0.8。所以点估计 ≥ −1.0 时，“2.5% 分位 ≥ −2.0”几乎总能满足，实际上判定就是点估计规则。这不算错，但要说清楚。
   - “持平”只看点估计，不看区间。
   - 参照只有一个 DataDecide 种子，种子间方差不在区间里，报告要写明。
9. **rt_osr_code_1600 第 E 节还没落实的两条。** E14：记录实际的 dtype 和 `_attn_implementation`。results JSON 里有 model_dtype，没有注意力实现。E15：`use_cache=False` 没采纳。它不改结果；如果采纳，verify 要同步。open-sci-ref 还需要第 5 节的检查：两个环境编出的 token id 逐个相同。
10. **几处零散的事。**
    - 包装是模块级替换，会作用于同一进程里所有 Qwen3.5 模型；位置参数传 g 时报 KeyError，只在 FLOOR 设好后才有效；同一进程里先后加载两个导出（下限相同）时，第二个模块的 CALLS 一直是 0，verify 会明确判失败。按“一个模型一个进程”运行就没问题，不用改。
    - avg_last4 的 meta 步数是复制来的，lm05b_export.json 里的 meta_step 会显示 28612，看 averaged_from 才对。
    - check_1415_ddconv.py 打印的标签写死成 “DataDecide-530M step32500”，300M 的日志里也是这句。记录里不要照抄这个标签。

## 三、容器里的测试（纯 Python 或 bash，没有 GPU，没有 transformers）

- `bash -n run_cloze_0830.sh` 通过；四个 .py 文件 `py_compile` 通过。sha16：export_floor 24cfc6eec153f03a，items 25e0f760abb97973，modeling a158ba8064002936（等于 MODELING_SHA16），verify 4b5936e525d82935，run c26677f688398f85。
- 包装逻辑：用假的 `transformers.models.qwen3_5.modeling_qwen3_5` 模块测试。
  - 建好模型以后，按模块名调用时 g 被截到下限：−30 变成 −20，chunk 和 recurrent 两个入口都是。
  - 建模型之前（FLOOR 为 None）不截，这是设计如此。
  - **在替换前拿到的函数引用不经过下限**（模拟类装饰器在定义时拿到的引用）。
  - 缺 lm05b_g_floor 时报 AttributeError，符合设计。
- items_0830：用假的 samples 文件测试。字符串和浮点两种 loglik 都能解析；缺任务、半截运行时 `extract` 照样 rc 0（重要 4）；`compare` 只比两边都有的题。
- run 脚本：把 R 换成临时目录，配假的 nvidia-smi、relay_lib 和 python。
  - 缺 verify JSON、或者 pass 不是 true：拒绝，退出 2。
  - 显存 5000 MiB 或有计算进程：拒绝，退出 3。
  - busy 为 1 且有训练进程：拒绝，退出 3。
  - busy 为 1 但没有训练进程：继续（有意如此）。
  - python 返回 5：脚本也返回 5。
  - 同名重跑：拒绝。
  - 实际传出去的参数是 `pretrained=…,dtype=float32,trust_remote_code=True`，没有 use_kernels，也没有 tokenizer。

## 四、按任务说明的 (a)–(g) 小结

- (a) 有效的条件是不 kernelize。有三点可以确认：
  - 前向在 L654/682/702 运行时按模块里的名字查找，g 一律用关键字传。
  - GPU 上 fla 的分派在被包住的函数里面完成（hub_kernels L643–671：CUDA 用 fla 的 chunk_gated_delta_rule，CPU 用 torch 参考实现），所以截过的 g 会进 fla。
  - g 只在 L651 算一次，没有别的地方再算 g 或调用内核。

  GDN 整层的 hub 内核在 A800 上不会生效。唯一可能绕过下限的是 kernelize（阻断 1）。另外要钉住 transformers 文件的哈希：以后若升级把调用改成 `self.xxx(...)`，verify 的 CALLS 会是 0，能抓住；但 CLI 那边没有对应的检查（重要 2）。
- (b) 见重要 2、次要 2。
- (c) 公平性：
  - dtype、batch、0-shot 一致；
  - trust_remote_code 只对我们的导出起作用，DataDecide 的分词器没有 auto_map；
  - 填充是右侧补 0、不传 mask，在因果条件下不影响打分位置。我们的 id 0 是分隔符，DataDecide 的 id 0 是 "|||IP_ADDRESS|||"，都无关；
  - BOS 与特殊符号、Pythia 的分词器、OLMoTokenizer 的解析，都要先做 CPU 预检（重要 3）；
  - max_length 见次要 3。

  最该先测的：每个模型目录用 CLI 参数在 CPU 上构造一次 HFLM；verify 用 HFLM 加载。
- (d) 见次要 1、2、5 和第三节。覆盖保护有效：输出存在就拒绝；导出先写 .tmp 再改名；verify 用 'x' 模式写。
- (e) 见重要 1、4、5 和次要 8。
- (f) 见重要 6 和次要 7。
- (g) 见次要 6。

## 五、计划复核与改进建议

- 计划能不能给出 framing (c) 的英文判定？能，前提是阻断 1 和重要 1、3、4 先改好。
  - 改完以后判定主要取决于点估计（次要 8）。
  - 可能被质疑的地方有三处：稳健性路径的 dtype 偏差（重要 5），污染（重要 6），只有一个参照种子。这三处都应在第一个结果之前写进登记。
- 建议的顺序：
  1. 修 run、verify 和 modeling 文件（use_kernels、离线、截断计数和日志行、TOKENIZER 参数、结果齐全检查），写 bootstrap 脚本，再请红队复审。
  2. CPU 预检所有模型目录。
  3. 登记判据和全部哈希，请用户确认默认线。
  4. 导出 28612 并 verify（用 HFLM 加载）。
  5. 冒烟测试，只看 compare 的输出。
  6. 跑 28612 和 DataDecide-300M。
  7. 稳健性路径和其余模型；污染检查用 CPU 并行跑。

## 六、没能核实的

- kernels 0.19.3 对函数级 kernelize 的具体实现：它改的是模块里的名字，还是被包住的对象（`kernels/_internals` 没读）。
- `tokenizer_class_from_name("OLMoTokenizer")` 在 5.27.1 里的实际结果，以及 Pythia main/ 里分词器的特殊符号设置。
- fla 在 fp32 输入下是否用 TF32。
- 数据盘的实际剩余空间（contents API 读不到）。
- 实例上进程的环境变量。
