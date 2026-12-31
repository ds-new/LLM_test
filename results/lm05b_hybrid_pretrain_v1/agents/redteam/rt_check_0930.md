# 红队复审记录：2026-12-31 09:30 完形评测修订脚本和登记草稿（rt_check_0930）

- 结论：**阻断 0 条，重要 5 条，次要 10 条**。上一轮的阻断 1 已经解决：所有模型都传 `use_kernels=False`，环境设 `USE_HUB_KERNELS=NO` 和离线，verify 改用 lm-eval 的 HFLM 在 cuda:0 加载。上一轮的重要和次要大多也已落实。这一轮的问题主要在五处：
  - 判据线仍可在看到高度相关的分数之后修改（重要 1）；
  - `TRITON_F32_DEFAULT=ieee` 盖不住 fla 在块内求逆时显式写死的 TF32（重要 2）；
  - verify 和 CLI 不在同一个进程环境里（重要 3）；
  - 污染规则在 BoolQ 这类任务上可能没有结果，或者被噪声触发（重要 4）；
  - CLI 证据行的行首匹配，现在能过只是因为前面碰巧有一条别的警告（重要 5）。
- 读实例：**09:29:26–09:38:47**（Asia/Singapore，UTC+8，以响应头 Date 为准；第一个 GET 是 Thu, 31 Dec 2026 01:29:26 GMT，最后一个是 01:38:47 GMT）。
  - 共 **77 次** contents API GET，都带 `cache: 'no-store'`：70 次 200，5 次 404，2 次响应被浏览器工具丢弃。
  - 5 次 404：`lm05b_agents/cloze_0900`（还没放上去，本身就是发现）；`fla/utils.py`（它是包，不是文件）；`fla/ops/cp.py` 两次（同样是包）；一次 samples 文件名为空的请求（12-25 那次运行没有 samples）。
  - 2 次被丢弃的是第一次读 `tokenizer/tokenizer.json` 和 `lm_eval/_cli/run.py`：结果太长，工具没有保留，Date 没记下；随后重读，tokenizer.json 只在页面里算哈希。
  - 浏览器调用 **21 次**：1 次列标签页，1 次 API 帮助和检查已有全局变量，3 次只打印已读到的内容（不发请求），2 次放大截图，其余 14 次读文件。
- 做法：
  - 在 JupyterLab 标签页里用 `JT.page.evaluate` 执行 fetch，方法 GET，带 no-store；哈希在页面里按 UTF-8 计算 sha256（下文 sha16 是前 16 位）。
  - 没有写实例文件，没有开终端，没有用 WebSocket，没有起进程，没有碰 GPU。
  - 没有改 JT，没有调用或覆盖 sh2、put、getn、getf（开始时 getf 未定义）。
  - **偏差**：函数和计数器用了 `rt0930_` 前缀，但各段脚本的顶层 `let`/`const` 还在 REPL 上下文里留下了一些不带前缀的名字：`r d s s2 f ev et ut pyL pyE spL spE LE LE3 hf tk tk4 TF mq hk mq5 hk6 TR kn co se cp jt FL ch imps mods all cf imps8 paths8 sp fi SRC tot cl LD names resName smpName R tn first u T0–T12`，以及 `g3 g4 g6 c7–c19`。这些名字只在 REPL 上下文里，不在页面里，也都不是 JT、sh2、put、getn、getf。如果主智能体的 REPL 里原来有同名全局变量（例如 `R`、`d`、`f`、`s`、`u`），值已被覆盖，用之前要重新定义。
- 旁观：浏览器工具每次自动附带 JT 页面的截图。从截图看到终端 2 里主智能体 09:19:28 查看了 DataDecide-530M 转换的日志、exports 列表、df 和 nvidia-smi（两张卡 0 MiB、0%），09:35:41 列出检查点和 Pythia 目录。我没有碰终端。
- 容器里做的事：
  - 读 9 个待审文件、上一轮记录（sha16 6ac69b30fe77b982）和 decisions.md（888fcd4c44de41c4，与任务说明一致）；
  - 读 rt_data_eval 第 1–3 条、v3.1 的 stage1_mix.yaml 和 anneal_mix.yaml、relay_v2 的 anneal_ab_B.yaml、scripts/eval_model.sh 和 lm_eval_wrapper.py；
  - 读 eval_dedup_en.py（0b0997c0cbaf23e0，与实例一致）；
  - 跑了 `bash -n`、`py_compile` 和四组纯 Python 测试（第三节），测试文件都在 /tmp/rt0930/。
- 两点声明：
  - 容器里其实装了 torch 2.8.0、transformers 5.27.1 和 kernels 0.19.3，与任务说明不同。我只 import 过一次 torch 和 transformers 来查版本，所有测试都用存根，没有用它们跑任何东西。
  - 容器里 transformers 的 modeling_qwen3_5.py、hub_kernels.py、modeling_utils.py、tokenization_auto.py 与实例逐字节相同（sha16 见第一节），所以有些源码是在容器里读的（只读，不运行）。
- 也读了用户记忆里的 lm05b 条目，只作背景，内容与 decisions.md 一致（framing (c)）。没有一条发现依赖它。

## 一、读到的实例文件（路径相对 /root，JupyterLab 的根目录是 /root）

| 文件 | 大小 | sha16 | 要点 |
|---|---|---|---|
| autodl-tmp/envs/lm05b_eval/…/lm_eval/evaluator.py | 30,402 B | 628120153cf24471 | L645–667 逐题记录："arguments"、"resps"、"filtered_resps"、"doc_hash"（L655），L666 `example.update(metrics)`，即逐题指标放在顶层；L409–412 config 里有 limit |
| …/lm_eval/loggers/evaluation_tracker.py | 26,111 B | 642d5a9b02a72a68 | L270 date_id；L277–279 结果文件放在 `output_path/<model_name_sanitized>/results_{date}.json`；L344–345 `samples_{task}_{date}.jsonl`；L353–364 arguments 改写成 `{"gen_args_i": {"arg_j": …}}`，resps 和 filtered_resps 经 sanitize_list 全部变成字符串 |
| …/lm_eval/utils.py | 28,562 B | 2729d2dc6c822a01 | L68–107 setup_logging 只给 "lm_eval" logger 加 StreamHandler（stderr），不碰 transformers 的 logger；L129 hash_string 是 sha256；L156–196 handle_arg_string：`False` 解析成布尔值，`2048` 解析成整数；L212–221 sanitize_list |
| …/lm_eval/models/huggingface.py | 78,180 B | 56d215b8f713d757 | 与上一轮同一文件。**L1394–1399 先建 tqdm 进度条，L1399 才进入循环，第一次 `_model_call` 在 L1503**；L745–820 `_create_model` 把多余参数原样传给 from_pretrained |
| …/lm_eval/api/task.py | 71,925 B | 4c25a4f194948848 | L1465–1466 loglikelihood 任务的 `acc = int(is_greedy)`；L1545–1546 选择题的 acc 和 acc_norm 取 1.0/0.0 |
| …/lm_eval/api/model.py | 21,823 B | b8b1db336e168b53 | 读了，与本次结论无关 |
| …/lm_eval/__main__.py；_cli/run.py | 288 B；18,044 B | d35b8a2be8e89912；3d2d970783035f71 | L484–491 结果表 print 到 stdout；运行路径里没有 os._exit 或 sys.exit |
| autodl-tmp/eval/lambada_check/float16/…step143000/results_2026-12-25T20-04-04.585044.json | 10,112 B | — | lm_eval_version 0.4.13；`n-shot` {"lambada_openai":0}；`n-samples` {"original":5153,"effective":5153}；`config.limit` null；`config.batch_size` 是字符串 "32"；`config.model_args` 是字典；`results` 的键形如 "acc,none"；`configs[task].num_fewshot` 0。这次运行没有 samples 文件 |
| autodl-tmp/envs/lm05b/…/transformers/models/qwen3_5/modeling_qwen3_5.py | 91,851 B | b80d2f47135677c6 | 与容器相同。L599–738 GDN 前向：L651 算 g；L653 只有缓存里有状态且 seq_len 为 1 时才走 recurrent；L667–671 没有缓存时 num_intermediate 为 0；L682 调 chunk；L701–712 的 recurrent 只算中间状态；**L625 的 causal_conv1d_forward 在 chunk 之前**；L245–268 causal_conv1d_fn 带回退装饰器，回退目标是 causal_conv1d 包 |
| …/transformers/integrations/hub_kernels.py | 37,288 B | 9f67008718621a19 | 与容器相同。L97–107 fla 支持的设备，fla 没有不支持的参数；L616–673 回退装饰器；**L659–665 回退时 `logger.warning_once`** |
| miniconda3/lib/python3.12/site-packages/triton/knobs.py | 16,188 B | 20af8839598599dd | L469–471 `language_knobs.fp32_default = env_opt_str("TRITON_F32_DEFAULT")` |
| …/triton/language/core.py | 119,331 B | 5c1281b67c0d949d | **L2011–2015：只有 `input_precision is None` 时才取 `knobs.language.fp32_default`**，显式给出的 input_precision 不受环境变量影响 |
| …/triton/language/semantic.py | 99,927 B | 3db4bee9427c7eb0 | L1464–1510 精度字符串检查 |
| …/triton/compiler/compiler.py；runtime/jit.py | 21,115 B；41,822 B | c37149275a03d063；ea831e03e0867565 | compiler.py L4 的 `get_cache_invalidating_env_vars` 来自 libtriton（C++）；L241–243 缓存键由源码、后端、选项和这些环境变量组成；jit.py L848–849 相同 |
| autodl-tmp/envs/lm05b/…/fla/ops/gated_delta_rule/chunk.py | 19,010 B | ee3729738b44f651 | 与上一轮同一文件 |
| …/fla/ops/gated_delta_rule/chunk_fwd.py | 3,363 B | 94609d9e42d22f8d | 前向顺序：chunk_gate_cumsum_fwd → chunk_gated_delta_rule_fwd_intra → chunk_gated_delta_rule_fwd_h → chunk_fwd_o |
| …/fla/ops/gated_delta_rule/chunk_fwd_intra.py | 21,699 B | 06291f7b1fda8b79 | **L35–49：FLA_TRIL_PRECISION 未设、triton < 3.6 且支持 TF32 时，SOLVE_TRIL_DOT_PRECISION 取 'tf32'**；L196、L203（L81 的 intra_sub_chunk kernel）和 L378、L379（L243 的 inter_solve kernel）显式传这个精度；L335、L441、L442 用 `allow_tf32=False`；L448 的入口在块长为 32 或 64 时启动这两个 kernel |
| …/fla/ops/common/chunk_o.py；chunk_delta_h.py | 26,867 B；32,040 B | f5153c75acebfbba；a2fc1c557d26705e | chunk_o 的 L28 DOT_PRECISION（tf32x3）只用在反向 L321–322；chunk_delta_h 有 20 处 tl.dot，都不显式指定精度 |
| …/fla/ops/utils/solve_tril.py；common/chunk_scaled_dot_kkt.py；gated_delta_rule/chunk_fwd_wy.py | 25,691 B；— ；— | 9d12001c3d92155a；3c615ab352704e18；c3a605255654a5cd | solve_tril.py L27 FLA_TRIL_PRECISION 默认 'ieee'；kkt 有 1 处 dot；wy 有 2 处，其中一处 `allow_tf32=False` |
| …/fla/utils/hardware.py；utils/env.py | — | 7e658e13e6cb123c；a6925c304eac557e | hardware.py L116 `IS_TF32_SUPPORTED = 计算能力主版本 >= 8` |
| 三处 site-packages 列表 | — | — | 训练 venv（33 项）：fla 0.6.2、kernels 0.19.3、transformers 5.27.1、huggingface_hub 2.8.0、tokenizers 0.23.3；评测 venv（55 项）：lm_eval 0.4.13、lm05b_env.pth，与训练 venv 除 pip 外没有重复的包；miniconda 基础环境（638 项）：torch 2.9.0、triton 3.5.0、transformers 4.57.6（被 5.27.1 遮住）、tqdm 4.68.3、accelerate 1.14.0、datasets 5.0.0、numpy 1.26.4；**三处都没有 causal_conv1d** |
| autodl-tmp/lm05b_env.sh | 397 B | 6f860fc1272557b5 | `PYTHONPATH=/root/autodl-tmp/lm05b`，**`TRITON_CACHE_DIR=/root/autodl-tmp/cache/triton`**，TORCHINDUCTOR_CACHE_DIR，HF_HOME，HF_ENDPOINT |
| autodl-tmp/cache/ | — | — | triton/ 下有 2662 个 kernel 目录，最早 12-25 13:20、最晚 12-27 09:26（本地时间），当时没有 TRITON_F32_DEFAULT；另有 inductor/、modelscope/、pip_tmp/ |
| autodl-tmp/data/tok/<9 个源>/meta.json | — | — | 都是 uint16、vocab 65536、sep 0，tokenizer_sha256_16 都是 **76bd3004e0a09566**；train token 数：fineweb_edu 6.331B、zh_fineweb_edu 3.046B、code 1.903B、finemath 2.709B、wiki 2.102B、fineweb_edu_score4 0.992B、zh_fineweb_edu_score4 1.439B、code_anneal 1.383B、finemath4 0.649B，**合计 20.555B** |
| autodl-tmp/tokenizer/tokenizer.json | 5,200,748 B | 76bd3004e0a09566 | 与 9 个 meta 里的分词器哈希一致 |
| autodl-tmp/lm05b_agents/eval_dedup_en.py | 25,291 B | 0b0997c0cbaf23e0 | 等于污染脚本里的 EVD_SHA16 |
| autodl-tmp/exports/ | — | — | dd300m_step45787/ 及其日志；dd530m_step32500/（7 个文件，model.safetensors 2,390,750,864 B，SOURCE.json） |
| autodl-tmp/exports/dd530m_step32500.conv.log | 1,300 B | 2eb33ac05ac5ba0d | 严格加载 ok，597.7M 参数，与独立前向差 0，因果性 ok，负对照 13.03 nats/token。**进度条用 '\r' 刷新、彼此之间不换行（3 个 CR）** |
| autodl-tmp/eval/ | — | — | 17 项，只有以前 Pythia、tiny、bpbcheck 的文件，没有 cloze_0900，也没有我们模型的完形结果 |

## 二、逐条发现

### 阻断

无。

### 重要

**重要 1：判据线仍可在看到高度相关的完形分数之后修改，而不被标成事后。**
- 证据：
  - 草稿 (5) 的顺序是冒烟之后先跑 22889 和 DataDecide-530M step32500 的全量（描述性），再跑 28612 和 DataDecide-300M。
  - (6) 允许用户"在 28612 或 DataDecide-300M 的第一个完形输出之前"改线。
  - 冒烟本身也会在 NAME.log 里留下 lm-eval 打印的结果表，并在 results JSON 里留下这两个模型 200 题的 acc。
- 为什么是问题：
  - 22889 就是 28612 退火前的检查点；DataDecide-530M step32500 是同一数据族，约 29.8B token。这两个模型的 8 项均值对 28612 减 DataDecide-300M 的 d 有很强的预示作用（推测：退火一般整体抬分，530M 通常高于 300M）。
  - 在这之后还能不加标记地改线，就等于看了分数再选线。上一轮重要 1 的本意是：任何与判据相关的完形输出出现之前就锁定。
- 建议（二选一，在第一个运行之前写进登记）：
  - 登记时就锁定默认线：本计划中任何模型的任何完形输出（包括冒烟）出现以后再改，一律标为事后。下一条回复仍请用户确认。
  - 或者把判据对放在冒烟之后、任何描述性全量之前。磁盘上的做法见次要 5 和第五节。

**重要 2：`TRITON_F32_DEFAULT=ieee` 不能让我们的 GDN 前向全部用 fp32 点积，登记里的这句话不成立。**
- 证据：
  - triton 3.5.0 core.py L2011–2015：只有 `input_precision is None` 时才取 `knobs.language.fp32_default`（knobs.py L470 读 TRITON_F32_DEFAULT）。
  - fla 0.6.2 chunk_fwd_intra.py L35–49：FLA_TRIL_PRECISION 未设、triton 低于 3.6、A800 支持 TF32（hardware.py L116）时，`SOLVE_TRIL_DOT_PRECISION = 'tf32'`。
  - 前向入口（L448 起）在块长 64 时启动 intra_sub_chunk（L81）和 inter_solve（L243）两个 kernel。其中 L196、L203、L378、L379 四处 tl.dot 显式传 `input_precision=SOLVE_TRIL_DOT_PRECISION`，环境变量盖不住。
  - 其余前向点积受这个变量控制：chunk_delta_h 的 20 处、chunk_o 前向、kkt、wy 都不显式指定精度；L335、L441、L442 用 `allow_tf32=False`，本来就是 ieee。
- 缓存这一层也没把握：
  - Triton 编译缓存键里的环境变量来自 libtriton 的 C++ 列表（compiler.py L4、L241–243；jit.py L848–849）。TRITON_F32_DEFAULT 在不在这个列表里，从 Python 源码看不出来，.so 也读不了。
  - lm05b_env.sh 把缓存设在 /root/autodl-tmp/cache/triton，那里的 2662 个 kernel 都是 12-25 到 12-27 编译的，当时没有这个变量。如果它不在缓存键里，以前编好的 fp32 kernel 会被直接复用，变量就完全不起作用（推测；取决于以前有没有在 GPU 上跑过 fp32 的 fla）。
- 影响：数值上可能很小，因为 TF32 只用在块内求逆的块乘积上；verify (c) 的界（max |dlogit| 5e-2、|dNLL| 1e-3、逐 token 1e-2）大概也测不出来。但登记写的是"Triton 内核里的点积全部 fp32"，这一点事实不成立，"我们的模型像参照模型一样全程 fp32"的对称性论证也就不完整。
- 建议：
  - run 脚本和 verify 都加 `FLA_TRIL_PRECISION=ieee`（verify 的 ENV 检查里也加）。
  - verify 和所有跑我们导出的 CLI 共用一个新建的专用 `TRITON_CACHE_DIR`，例如 /root/autodl-tmp/cache/triton_0900。
  - 首次调用行把这两个变量和 TRITON_CACHE_DIR 的值打出来，run 脚本检查。
  - 登记改为"FLA_TRIL_PRECISION=ieee 加 TRITON_F32_DEFAULT=ieee，用新建的编译缓存"。fla 的这些精度常量在导入时就定下了，同一个进程里切换不了；如果想要 TF32 对 ieee 的描述性对照，只能另起一个进程，不做也可以。

**重要 3：verify 的进程环境和 CLI 的不是同一个；run 脚本也只核对了权重的哈希。**
- 证据：
  - verify 按文件头的命令先 source lm05b_env.sh（PYTHONPATH、TRITON_CACHE_DIR=/root/autodl-tmp/cache/triton、TORCHINDUCTOR_CACHE_DIR、HF_ENDPOINT），不带 `-I`，在 /root/autodl-tmp/lm05b 下运行；ENV 只检查 3 个变量。
  - run 脚本用 `env 变量=值 …` 启动 lm-eval，只增不清，调用者 shell 里已有的变量都会带进去。截图里终端 2 的提示符是 "(lm05b)"，说明那个 shell 激活过环境，很可能 source 过 lm05b_env.sh。所以 CLI 用的 Triton 缓存、FLA_*、TRANSFORMERS_VERBOSITY 等取决于是谁、在哪个 shell 里调用的。
  - run 脚本只比对 model.safetensors 的 sha256，不比对 config.json（lm05b_g_floor 和 auto_map 都在里面）、modeling_lm05b_floor.py 和分词器文件。verify 记了 modeling_sha256 和 export_info_sha256，run 脚本没用。
- 为什么是问题：
  - 登记写的是"在 CLI 的环境里"加载；实际上 verify 通过的是另一个环境里的路径（编译缓存、sys.path、工作目录都可能不同）。
  - 导出目录里的配置、自定义代码或分词器在 verify 之后被改过，run 脚本照样放行。首次调用行能兜住 floor 值和类，兜不住分词器和其他配置。
- 建议：
  - 把环境写成一个文件，例如 cloze_0900/env_0900.sh。run、verify、precheck 都用白名单方式启动（`env -i PATH=… HOME=…` 加上这个文件里的变量）。
  - verify 也用 `python -I`、空工作目录启动；它自己 `sys.path.insert(0, CODE)` 就够了。
  - verify 把相关的 os.environ 全部写进 JSON；run 脚本对比 verify JSON 里的环境，并按 lm05b_export.json 的 files_sha256 核对导出目录里的每个文件，不只是 model.safetensors。

**重要 4：污染规则可能没有结果，也可能被噪声触发。**
- (i) BoolQ 这类任务可能全部命中：
  - 命中的定义是：这道题任一请求串（包括上下文和所有选项）里的任一 13-gram 出现在训练分片里。
  - BoolQ 的段落取自英文维基。我们的 wiki 源（2.10B token）来自 wikimedia/wikipedia 的 20231101.zh 和 20231101.en（prepare_data.sh L90），fineweb_edu 里也有维基镜像。HellaSwag 约 6.8K 题来自 WikiHow（rt_data_eval 第 3 条）。所以 BoolQ 很可能大部分甚至全部命中（推测，要跑了才知道）。
  - 容器测试 C4：某任务全部命中时，`bootstrap_0900.py --exclude` 直接拒绝（"--exclude leaves no item of boolq"），登记的"干净子集判定"就没有结果。
  - 只剩少量题时，这一项在干净子集 8 项均值里的方差很大，判定可能只因噪声就与全量不同，被标成"对污染敏感"。容器测试 B6：在随机假数据上随意去掉 BoolQ 和 HellaSwag 各一半，判定就从 near parity（d −0.74，下界 −1.78）变成 not near parity（d −0.94，下界 −2.05）。
- (ii) "任一 13-gram"对长题偏宽：BoolQ 段落、LAMBADA、HellaSwag 的上下文很长，常见搭配在 205 亿 token 里碰巧出现的机会不小；命中也可能只来自上下文，与答案无关。容器测试 C3（假数据里所有题共用一个 13-gram）显示，共享短语会让整个任务全部命中。
- (iii) 没有正对照：
  - 分词器一致这一点我核实过：9 个源的 meta.json 里 tokenizer_sha256_16 都是 76bd3004e0a09566，与 tokenizer/tokenizer.json 的 sha256 前 16 位相同。
  - 但脚本本身不检查"已知的训练片段必须能找到"。万一规范化、路径或 dtype 出错，输出会是"没有污染"，这是最危险的失败方向。
- (iv) 来源不受约束：脚本接受带 `--limit` 的运行（容器测试 C5：200 题的运行照样 rc 0），bootstrap 也接受这样的输出；bootstrap 不核对 exclude 文件来自哪次运行、哪个脚本版本、哪些数据源。
- 建议（在第一个结果之前登记）：
  - 两档定义并列报告：宽档（任一 13-gram）和严档（至少一半 13-gram 命中，或命中覆盖正确选项或续写的 token）。写明由哪一档决定"敏感"标签，我建议用严档。
  - 每个任务的干净子集设下限，例如不少于 100 题或 10%。不足的任务退出干净子集均值，均值按剩下的任务算，并在报告里明说。
  - "敏感"不只看档位是否改变，例如还要求干净题与命中题之间 d 的差的配对 bootstrap 区间不含 0。
  - 正对照：每个源随机取若干个 64-token 窗口，解码再编码，要求它们的 13-gram 全部找到。负对照：随机 token 序列，要求 0 命中。
  - 污染脚本拒绝 config.limit 非空或题数不全的运行；bootstrap 核对 exclude 文件里的 run、samples_sha256、script_sha16 和 sources。
  - 按 rt_data_eval 第 3 条，HellaSwag 的 WikiHow 子集单列。

**重要 5：首次调用证据行落在 lm-eval 进度条的同一行；行首匹配现在能过，只是因为前面碰巧有另一条警告。**
- 证据：
  - huggingface.py L1394–1399 在第一个 `_model_call`（L1503）之前就建好了 tqdm 进度条。tqdm 用 '\r' 刷新，不换行；实例上 dd530m_step32500.conv.log 里的进度条就是这样（3 个 CR，彼此之间没有换行）。
  - 所以首次调用行接在 "…0/N [00:00<?, ?it/s]" 后面。run 脚本用 `^\[lm05b_floor\] first call:` 加 re.M 匹配，只认 '\n' 之后的行首。
  - 容器模拟 A1：真 tqdm，v2 modeling 原文件（存根 torch），run 脚本里原样抽出的检查代码。结果是 "no first-call line on cuda with floor 20"，返回 1，run 脚本据此会给 4。
- 为什么现在大概率还能过：
  - 实例上没有 causal_conv1d 包。transformers 的 causal_conv1d_fn 回退装饰器第一次调用时会 warning_once 一条 "falling back to its reference PyTorch implementation"（hub_kernels.py L659–665）。
  - 这条警告出现在同一次前向里、chunk 调用之前（modeling_qwen3_5.py L625 先于 L682），写到 stderr，以换行结尾。lm-eval 的 setup_logging 不碰 transformers 的 logger。
  - 容器模拟 A2 加上这条警告后，检查通过。
- 风险：现在能过，靠的是一条不相干的警告。以后装了 causal-conv1d、设了 TRANSFORMERS_VERBOSITY=error，或者 transformers 改了这条提示，我们模型的每次运行都会退出 4。失败在安全方向，但要重跑，还要改登记。
- summary 行在 atexit 时打印，前面是以换行结尾的 stderr 内容，行首匹配没问题，模拟里也通过。
- 建议：
  - modeling 里两处 print 前加 "\n"（作为 v2.1，重新钉哈希），或者 run 脚本去掉 `^`。容器测试 A3、A4：两种改法都通过。
  - 更稳的做法：证据行另写到一个文件，路径由环境变量给出，追加写并 flush，run 脚本检查那个文件。

### 次要

1. **`_implementation()` 在实例上只会打出 "unknown (TypeError)"。**
   - kernels 0.19.3 把被装饰的函数变成 nn.Module 实例（容器里同版本 kernels 的 layer.py L465–474、L835–856），而 inspect.getclosurevars 不接受实例。要看实际实现，可以先取 `type(fn).forward` 的闭包变量 `func`，再取它的闭包。
   - 顺带解决上一轮"没能核实"的一项：函数级 kernelize 的分派发生在这个 Func 实例的 forward 里（按 id(self) 查 `_ACTIVE_KERNEL_FUNCS`），而我们的包装包住的正是这个实例，所以即使被 kernelize，下限也不会被绕过。`use_kernels=False` 仍然需要，因为离线时加载会去 Hub 取内核。这一点是从容器里同版本的源码读出来的。
2. **首次调用行里的 TF32 字段 run 脚本没检查；`cudnn.allow_tf32=False` 多半是空操作。**
   - 首次调用行记了 cudnn_tf32 和 matmul_tf32，run 脚本不检查。建议正则要求 `cudnn_tf32=False matmul_tf32=False`，并把重要 2 的环境变量值也打进这一行。
   - GDN 的短卷积是 fp32 的 depthwise conv1d（causal_conv1d_fn 的 torch 回退，L245–268，`F.conv1d(groups=hidden_size)`）。PyTorch 对 fp32 depthwise 卷积很可能走自己的 kernel 而不是 cuDNN（推测，没核实），所以这一行多半是空操作，无害。
   - 放在 modeling 里是导入时的进程级隐式副作用。对称的做法是在 run 环境里给所有模型设 `NVIDIA_TF32_OVERRIDE=0`。
   - torch 2.9.0 下读写旧 API 可能打一条弃用警告。首次调用的 print 里读旧 getter 时没有 try；如果进程里有别的代码用新 API（fp32_precision）设了不一致的值，会抛异常、打断评测（推测，概率低，失败是响的）。
3. **atexit 里读 CUDA 张量一般可靠，可以去掉这层依赖。**
   - lm-eval CLI 正常返回（_cli/run.py 里没有 os._exit），Python 的 atexit 在解释器拆除之前运行，CUDA 上下文还在。
   - 出错时打 "unreadable(...)"，run 脚本判失败，是安全方向。
   - 建议每次调用就用 `int(below)` 累加到 CPU。每次前向 18 次同步，开销可以忽略。
4. **run 脚本的几个细节。**
   - 采样子进程没有 trap，脚本被杀时会留下每 120 秒跑一次 nvidia-smi 的循环；`kill` 只杀子 shell，sleep 会留到结束（无害）。
   - 没有强制要求 precheck 的 JSON 存在且 ok。
   - NAME.log 不记录 run 脚本自己的哈希和实际传给 lm-eval 的环境。
   - 训练进程的匹配模式 `lm05b[.]trai[n]|run_trai[n]` 与 decisions 里记载的启动方式（`-m lm05b.train`、`run_train*`）对得上；训练已经结束，这只是兜底。
5. **磁盘和顺序。**
   - 09:19:28 主智能体终端里 df 显示的可用空间约 6.0 GB（6000829952，是我从半尺寸截图上读的，可能有一两位读错）。
   - 导出 22889（约 2.1 GB）后约剩 3.6 GiB，还能跑（要求 ≥3 GiB）。但导出 28612 要求 ≥4 GiB，必须先删 22889 导出或 DataDecide-530M 转换件。草稿 (10) 的"跑完就删"应写成"下一次导出之前删"。
   - 阈值不一致：导出要求 4 GiB，导出本身占 2.1 GB，导完可能不到 3 GiB，run 脚本就会拒绝。建议导出门槛改成 3 GiB 加 2.1 GB 加余量，约 5.5 GiB。
   - 约 17 次全量运行的 samples 合计约 1–1.5 GB（推测），后期余量会变紧；描述性运行的 samples 可以 gzip。
   - DataDecide-530M step57776 的转换用 check_1415_ddconv.py，它有没有剩余空间守卫我没看。
   - Pythia step19000 在 (5) 的运行列表里，而 08:15 第 (7) 条在问是否删除 step2000/3000/19000：要写明 19000 跑完之前不删。
6. **冒烟的"不许有对错翻转"太严，也不核对两次运行的设置。**
   - lambada 的 is_greedy 和选择题的 argmax 遇到近似平局时，1e-6 量级的差异也会翻转。建议只把两选项 loglik 差大于 1e-4（举例）的翻转算作翻转，或者允许 1 个翻转，前提是它对应的 |Δll| ≤ 1e-4。
   - smoke_0900.py 不读 results JSON，不核对两次运行是同一个模型、batch 分别是 1 和 32。
7. **bootstrap 不核对两次运行用的是登记的设置。**
   - 应核对：model_args 除 pretrained 和 tokenizer 外相同（dtype float32、use_kernels False、use_cache False、max_length 2048、trust_remote_code）；batch_size 相同（results 里是字符串 "32"）；lm_eval_version 为 0.4.13；versions 和 task_hashes 相同。
   - 现在任意两次满题数的运行都能出判定。
8. **登记的措辞和占位符。**
   - (a) 第二条开头写"registered before any cloze output of any model"，不准确：12-25 的 Pythia CLI LAMBADA 结果和 12-26 的包装器结果都已存在。建议改成"本计划中任何模型在这套设置下的任何完形输出之前"。我们的模型确实还没有完形输出：eval/ 下没有，cloze_0900 也不存在。
   - (b) 第一条只写了 DataDecide-300M 转换的细节，DataDecide-530M step32500 也应写上：日志 2eb33ac05ac5ba0d，严格加载 ok，与独立前向差 0，因果性 ok，负对照 13.03 nats/token，597.7M 参数。
   - (c) RT0830_SHA：容器里 rt_check_0830.md 的 sha16 是 6ac69b30fe77b982。脚本哈希的占位符：MOD 9262de1ec04eff46、EXP f23b027ef730c16e、VER 58c9969d8ac61b52、RUN 7a27f0276b4d9264、PRE 2086114f808b540c、SMK dd7cc24a71544280、BOOT 137e30ed0a8e5b82、CON 7e5afa5765c9a133。这是本次审的版本，按重要 2–5 修改后要重算。
   - (d) "in the CLI's environment"见重要 3；"full fp32 dot products"见重要 2。
9. **rt_data_eval 第 2 条建议的两个数字没有登记。** 即去掉 BoolQ 的七项均值，以及 BoolQ 上答 yes 的比例。照那一条的估计，BoolQ 的 yes/no 偏置能把 8 项均值移动约 1 分。建议作为描述性数字登记，不改判据。
10. **verify 的 GPU 空闲检查只看显存。** 它要求用量 ≤2 GiB；计算进程列表只记录、不检查，同一张卡上有别的小进程也会放行。建议与 run 脚本一致，要求计算进程数为 0。

## 三、容器里的测试（纯 Python 和 bash；torch 和 transformers 用存根；文件在 /tmp/rt0930/）

- 语法和哈希：
  - `bash -n run_cloze_0900.sh` 通过；7 个 .py 文件 `py_compile` 通过。编译产物写到 /tmp/rt0930/pyc，s0900/__pycache__ 的时间戳没变。
  - 审的版本（sha16）：bootstrap 137e30ed0a8e5b82、contam 7e5afa5765c9a133、export f23b027ef730c16e、modeling 9262de1ec04eff46（等于 export 里的 MODELING_SHA16）、precheck 2086114f808b540c、smoke dd7cc24a71544280、verify 58c9969d8ac61b52、run 7a27f0276b4d9264、草稿 52bbc3a6a7d1e1b5。09:51 复核过，没有变化。
- A 证据行。用了存根 torch（numpy 实现）、存根 Qwen3.5 模块（闭包形状仿照 hub_kernels 的回退装饰器）、真 tqdm 4.70.2、v2 modeling 原文件，以及从 run 脚本里原样抽出的检查代码 outcheck.py。模拟顺序按 lm-eval 0.4.13：先建进度条，再进入前向，每次前向调 18 次 chunk，结果表打到 stdout，正常退出。
  - A1 不带回退警告：首次调用行接在 "…0/70 [00:00<?, ?it/s]" 后面；检查输出 "no first-call line on cuda with floor 20"，返回 1。
  - A2 带上 causal_conv1d 回退警告：检查通过。
  - A3 modeling 的 print 前加 "\n"：通过。A4 run 脚本去掉 `^`：通过。
  - 打印格式：首次调用行是 `[lm05b_floor] first call: entry=chunk floor=20.0 device=cuda:0 dtype=torch.float32 shape=(32, 50, 16) clamped=2085 of 25600 implementation=… cudnn_tf32=False matmul_tf32=False`；summary 行是 `chunk=54 recurrent=0 clamped=113405 floor=20.0`（3 次前向，每次 18 次 chunk）。floor 打成 20.0，device 字段是 cuda:0，正则里的 `device=cuda` 按前缀能匹配上。
  - 退出顺序：atexit 先于 stdout 的最后一次 flush（order.log），所以 summary 行会出现在结果表之前，前面是完整的 stderr 行。
  - 对可调用实例调用 inspect.getclosurevars 会抛 TypeError（次要 1）。
- B bootstrap。按 0.4.13 格式生成假运行（arguments 改写成 gen_args，resps 是字符串，lambada 的 acc 是整数，选择题是 1.0/0.0），8 项满题数，外加 openbookqa 500 题。
  - B1 正常：rc 0，约 2.1 s；d 与独立重算相差 3e-16。
  - B2 重跑：输出 JSON 完全相同；输出文件已存在时拒绝（rc 2，'x' 模式）。
  - B3–B5：带 limit 200、doc_hash 不同、results 文件均值差 1e-6、exclude 越界、exclude 让 boolq 一题不剩，五种情况都拒绝（rc 2）。
  - B6：exclude 掉一半 boolq 和一半 hellaswag，全量是 near parity，干净子集变成 not near parity（重要 4）。
- C 污染检查。check_0900_contam.py 的副本只改了 ROOT 和 CHUNK（改成 1024）；用真的 eval_dedup_en.py 副本和存根分词器。
  - C1 正对照：把 piqa 第 5 题的整条请求串放进 wiki 分片，命中，且命中的 13-gram 不少于一半。
  - C2 块边界：arc_easy 第 7 题的一个 13-gram 横跨第 1024 个 token，命中，说明块之间重叠 12 个 token 是对的。
  - C3 共享短语：假数据里所有题共用同一个 13-gram 时，9 个任务全部 100% 命中。这是假数据造成的，但说明"任一 13-gram"对共享短语很敏感。
  - C4：BoolQ 段落全部放进 wiki，boolq 100% 命中，`bootstrap --exclude` 拒绝。
  - C5：limit 200 的运行，污染脚本 rc 0，bootstrap 也接受它的输出。
  - C6 速度：一个 2^24-token 块，哈希 0.74 s，位图筛选加 member 0.28 s。按 205.55 亿 token 外推，单进程约 21 分钟（容器的 CPU；实例上跑 nice 19，推测 20–60 分钟）。内存：位图 512 MB，每块的临时数组约 1 GB。
- D 冒烟：两次相同时 PASS；一个 loglik 差 2e-3 时 FAIL；一个 lambada 对错翻转时 FAIL；缺任务时拒绝（rc 2）。

## 四、按任务说明的 (a)–(h) 小结

- **(a) 上一轮 17 条的落实情况：**
  - 阻断 1：已解决（use_kernels=False、USE_HUB_KERNELS=NO、HF_HUB_OFFLINE=1；verify 用 HFLM 在 cuda:0 加载，并检查类、floor、use_kernels、max_length）。新问题见重要 3。kernelize 会不会绕过下限的疑虑可以放下（次要 1）。
  - 重要 1：部分解决（冒烟换成非判据模型，并写明用户没有明确确认）。新漏洞见重要 1。
  - 重要 2：已解决（GPU 上 logits 和逐 token 的界、b′ 对照、截断计数、每次前向 18 次 chunk、CLI 证据行）。证据行的匹配脆弱，见重要 5。
  - 重要 3：已解决（precheck、RC_TOKENIZER、Pythia 用 main/）。precheck 没被强制，见次要 4。OLMoTokenizer 的问题：5.27.1 找不到这个类名时回退到 TokenizersBackend（tokenization_auto.py L987–989），可以加载；会不会加特殊符号由 precheck 记录。
  - 重要 4：已解决（满题数、doc_hash、均值、0-shot、limit、固定 rng、分位数方法、不取整）。没有核对登记的设置，见次要 7。
  - 重要 5：已解决（两条路径都用 bf16、只取点估计、定义了"一致"）。包装器的 HF 后端先在 CPU 上加载再 `.to(cuda)`，from_pretrained 默认 kernelize 只针对 CPU，没有映射，12-26 就是这样跑的，没有问题。
  - 重要 6：已登记，脚本也写了；规则和实现的问题见重要 4。
  - 次要 1：已解决（结果齐全检查；被拒时不留 NAME.gpu.txt；`-I` 加空目录；路径校验；剩余空间；读不到进程表就拒绝）。新细节见次要 4。
  - 次要 2：已解决（GPU 空闲、注意力实现、dtype、走 lm-eval 的 tok_encode）。空闲检查只看显存，见次要 10。
  - 次要 3：已解决（统一 max_length=2048）。
  - 次要 4：部分解决，见重要 2。
  - 次要 5：已解决（冒烟通过线）。翻转规则太严，见次要 6。
  - 次要 6：已解决（剩余空间守卫、记录先拷到 records/、只删 exports/ 下的东西）。阈值不一致和删除时机见次要 5。
  - 次要 7：已解决（step19000、FLOPs 附录、+1 分只报数字、学习率阶段说明、12-26 的 Pythia 数字不混比）。19000 与删除提问冲突，见次要 5。
  - 次要 8、9、10：已解决或已注明。
- **(b) verify 与 CLI 的加载路径：**
  - HFLM 参数一致。CLI 的 model_args 经 handle_arg_string 解析成布尔值和整数，与 verify 直接传入的值相同；CLI 的 batch_size 是字符串 "32"，HFLM 自己转成整数。设备、dtype、use_cache 也一致。
  - 不一致的是进程环境（重要 3）和 Triton 的精度与缓存（重要 2）。
  - 通过条件能不能在 CLI 路径有问题时仍然通过：能。verify 覆盖不到 CLI 的环境差异，也覆盖不到导出目录里非权重文件的改动；GPU 的界宽到 TF32 也能过。但下限没生效、加载了别的模块、用了 hub 内核这几种情况，CLI 的证据行和 use_kernels=False 能兜住。
- **(c) 证据行：**
  - 格式对得上：floor 打成 20.0，device 字段是 cuda:0。行首锚定脆弱，见重要 5；atexit 见次要 3；采样子进程见次要 4。
  - 退出码路径正确：lm-eval 返回非 0 时原样返回；返回 0 但检查失败时给 4；运行前被拒给 2 或 3。
- **(d) lm-eval 0.4.13 的文件格式与三个脚本的解析一致：**
  - doc_hash 存在（evaluator L655）。逐题的 acc 和 acc_norm 在顶层（L666）：lambada 的 acc 是整数（task.py L1466），选择题是 1.0/0.0（L1545–1546）。
  - resps 被改写成字符串，形如 `[[["-12.3","False"]], …]`（tracker L359），smoke 取 `x[0][0]`，正确。arguments 被改写成 `{"gen_args_i": {"arg_0": 上下文, "arg_1": 续写}}`（L353–357、L363），contam 按编号排序后拼接，正确。
  - n-shot、configs[task].num_fewshot、config.limit、n-samples 的格式以实例上 12-25 的结果文件为准（第一节），bootstrap 的检查与之相符。
  - 结果和 samples 文件在 `output_path/<model_name_sanitized>/` 下（L277–279、L341–345），三个脚本的递归 glob 都能找到。
- **(e) TRITON_F32_DEFAULT 和 cuDNN：**
  - TRITON_F32_DEFAULT 只部分生效，见重要 2。
  - 不会编译失败：ieee 在允许的精度列表里，core.py 的断言只禁止同时给 input_precision 和 allow_tf32；用 `allow_tf32=False` 的三处本来就是 ieee。
  - 副作用是 fp32 点积改用 FMA，更慢。参照模型不跑 Triton，不受影响。
  - `cudnn.allow_tf32=False` 见次要 2。
- **(f) 污染检查的定义和实现：**
  - 实现层面都对得上：数据源列表与 stage1_mix.yaml 和 anneal_ab_B.yaml 一致（9 个源，wiki 两个阶段都用）；uint16、vocab 65536、sep 0 与 meta.json 一致；分词器哈希一致；按 meta['train'] 逐个分片 memmap；块之间重叠 12（C2）；位图 2^32 bit 即 512 MB；member 用 searchsorted；内存和时间见 C6。
  - 问题在定义和规则，见重要 4。
- **(g) 登记草稿：** 见重要 1–4 和次要 8。可被事后操纵的地方有四处：改线的时间窗（重要 1）；bootstrap 不核对设置（次要 7）；exclude 文件的来源（重要 4 第 (iv) 点）；导出目录里的非权重文件（重要 3）。
- **(h) 磁盘和顺序：** 见次要 5 和第五节。

## 五、计划复核与改进建议

- **计划能不能给出 framing (c) 的英文判定？** 能。改完重要 1–5 以后，判定主要由点估计决定；上一轮次要 8 的说法仍然成立。随机假数据上 bootstrap 的标准差是 0.53，真实的逐题配对数据会更小，约 0.4。最可能被质疑的仍是三处：只有一个 DataDecide 种子；污染，尤其是 BoolQ 和 HellaSwag；BoolQ 的 yes/no 偏置。
- **建议顺序：**
  1. 先改代码和登记，再请红队复审这几处改动（范围小）：
     - modeling 改成 v2.1：print 前加 "\n"，可选另写证据文件；
     - 写一个 run、verify、precheck 共用的环境文件：FLA_TRIL_PRECISION=ieee、专用的 TRITON_CACHE_DIR、`env -i` 白名单；
     - run 脚本核对导出目录的全部文件哈希和 verify 记录的环境；
     - 污染脚本加正负对照，拒绝 limit 运行；bootstrap 核对设置和 exclude 来源；
     - 登记：锁线、污染两档和子集下限、措辞。
  2. 在 CPU 上预检所有模型目录，可以与第 4 步并行。
  3. 登记判据和全部哈希，锁定默认线，并请用户确认。
  4. 导出 22889，verify，然后冒烟：22889 和 DataDecide-530M，batch 1 和 32，可以两张卡并行。
  5. 之后看第 3 步怎么定：
     - 如果登记时就锁线：按草稿的顺序，先删 22889 导出和 DataDecide-530M 转换件，再导出 28612。
     - 如果要在看分数之前给用户改线的机会：先删 DataDecide-530M 转换件，导出 28612，verify，跑判据对；然后跑 22889 全量并删它的导出；最后重新转换 DataDecide-530M，跑它的描述性全量。
  6. 第一个全量运行一结束，就可以在 CPU 上跑污染检查。请求串与模型无关，可以与 GPU 运行并行。
  7. 跑稳健性路径和其余描述性模型，同一时间只保留一个额外的导出。
- **改进建议（不影响判据）：**
  - 报告去掉 BoolQ 的七项均值和 BoolQ 上答 yes 的比例；
  - HellaSwag 的 WikiHow 子集单列；
  - 描述性运行的 samples 文件压缩；
  - 每次运行在 NAME.log 开头记下脚本哈希和传给 lm-eval 的环境。

## 六、没能核实的

- TRITON_F32_DEFAULT 是否在 libtriton 的缓存失效环境变量列表里（在 C++ 的 .so 里）；/root/autodl-tmp/cache/triton 里有没有以前编好的 fp32 fla kernel。
- PyTorch 2.9.0 对 fp32 depthwise conv1d 是否走 cuDNN（决定 `cudnn.allow_tf32=False` 有没有实际作用）。
- BoolQ、HellaSwag、LAMBADA 在我们训练数据里的实际命中率，要跑过脚本才知道。
- 数据盘的准确剩余空间：只从截图读到约 6.0 GB，contents API 读不到。
- 实例上 kernels 0.19.3 的 layer.py 我没读，结论来自容器里同版本的文件。
- 实例上调用 run 脚本的那个 shell 的环境，比如有没有 source 过 lm05b_env.sh、设没设 FLA_* 和 TRITON_*。
