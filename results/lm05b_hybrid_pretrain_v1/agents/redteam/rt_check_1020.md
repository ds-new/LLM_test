# 红队复审记录：2026-12-31 10:20 完形评测脚本第三轮（rt_check_1020，只看改动和改出的新问题）

- 结论：**阻断 1 条，重要 0 条，次要 7 条**。上一轮的 5 条重要和大部分次要都已改到位。
- 阻断出在新加的一致性检查：`bootstrap_0900.py` 的 `strip_model` 把 model_args 当成字符串来处理，而 lm-eval 0.4.13 在结果文件里把它存成字典。两次运行只要是不同的模型，就会以"model_args 除模型外不同"为由被拒绝。所以登记的判定在真实的判据对上算不出来。
- 审的版本（sha16，与主智能体给的一致，10:11 复核）：

  | 文件 | sha16 |
  |---|---|
  | env_0900.sh | dbfdb04c78479af3 |
  | modeling_lm05b_floor.py v3 | eeec40ea29da1a26（等于 export 里钉的 MODELING_SHA16） |
  | export_floor_0900.py | 023e40c17fc6bd90 |
  | verify_export_0900.py | 0049144f4e012f3a |
  | run_cloze_0900.sh | cefa97e1e515c2b5 |
  | precheck_0900.py | f0ff426d594b6065 |
  | smoke_0900.py | 40fedee39f512386 |
  | bootstrap_0900.py | 5c7b863efbbf9d43 |
  | check_0900_contam.py | f6cd07bf68e59e4d |
  | dec_0930_draft.md | 07fc5f3f7e1f76e1 |

- 读实例：**10:17:40–10:17:41**（Asia/Singapore，以响应头 Date 为准：Thu, 31 Dec 2026 02:17:40 GMT 到 02:17:41 GMT）。
  - **6 次** contents API GET，都带 `cache: 'no-store'`：4 次 200，2 次 404（`lm05b_agents/cloze_0900` 和 `eval/cloze_0900` 都还不存在）。
  - 浏览器调用 3 次：列标签页、读文件、打印已取回的结果（不发请求）。
  - 这一轮所有脚本都包在 `async` 立即执行函数里，只留下 `globalThis.rt0930b_res / rt0930b_n / rt0930b_first / rt0930b_last` 四个全局名字，没有不带前缀的变量。
  - JT 还在（REPL 上下文没有重置），所以上一轮留下的那些不带前缀的名字大概也还在，我没有去动它们。
  - 没有写实例文件，没开终端，没碰 GPU，没有调用或覆盖 JT、sh2、put、getn、getf（getf 仍未定义）。
- 容器：只读 /home/claude/sync/s0900/；测试副本和假数据都在 /tmp/rt0930/（r3/、r3runs/）。

## 一、这一轮读到的实例内容

| 内容 | 要点 |
|---|---|
| eval/lambada_check/float16/…/results_2026-12-25T20-04-04.585044.json | `config.model_args` 是对象：{"pretrained": …, "tokenizer": …, "dtype": "float16", "use_kernels": false}；`config.batch_size` 是字符串 "32"；`versions` 为 {"lambada_openai": 1} |
| envs/lm05b_eval/…/lm_eval/evaluator.py（30,402 B，与上一轮同一文件） | L173–177、L238、L293–296 接受字符串或字典两种 model_args，L396 把 model_args 写进 config。命令行给的字符串会被解析成字典再写入（12-25 那个文件就是从命令行字符串来的） |
| autodl-tmp/tmp/ | 28 项，没有 triton_0900，所以新缓存第一次用时是空的 |
| lm05b_agents/cloze_0900、eval/cloze_0900 | 都是 404：脚本还没放上去，也还没有任何输出 |
| exports/ | 与上一轮相同：dd300m_step45787、dd530m_step32500 及各自的日志 |

## 二、发现

### 阻断

**阻断 1：bootstrap 的"除模型外 model_args 相同"检查对 0.4.13 的结果文件永远不成立，判据算不出来。**
- 证据：
  - `strip_model(ma)` 的写法是 `','.join(x for x in str(ma).split(',') if not re.match(r'\s*(pretrained|tokenizer)=', x))`。
  - 0.4.13 写的 `config.model_args` 是字典：实例上 12-25 的结果文件就是这样，evaluator L396 也是直接写入。`str(dict)` 的样子是 `{'pretrained': '…', …}`，里面没有 `pretrained=`，所以 pretrained 和 tokenizer 都去不掉，28612 和 DataDecide-300M 的路径不同，比较必然不等。
  - 容器测试 E1：按真实格式造了两份结果（model_args 是字典，两边只有 pretrained 不同），新版 bootstrap 拒绝，提示"the two runs differ in model_args beyond the model"，退出码 2。
  - 单独测这个函数：字典形式比较结果为不等；字符串形式（`pretrained=/x,dtype=float32,…`）比较结果为相等。也就是说，这个函数只对字符串测过。
- 后果：两个判据运行（GPU 上约 40 分钟）跑完以后，登记的判定脚本会拒绝出结果。到那时再改脚本，就成了在看到结果之后改登记过的代码。
- 建议：
  - 先判断类型：是字典就去掉 'pretrained' 和 'tokenizer' 两个键再比较；是字符串就按同一规则解析成字典再比较。
  - 拿实例上 12-25 的那个结果文件复制两份、改掉 pretrained，做一次真实格式的测试。改完重新钉哈希。
  - smoke 的同类检查比较的是两份完整的 model_args，同一个模型两次运行完全相同，不受影响（容器测试 F1 通过）。

### 重要

无。

### 次要

1. **污染规则只改了"可能没有结果"那一半。**
   - 已改：干净题少于 100 的任务两边都去掉；不足 4 个任务就记为"不可计算"；加了正负对照；拒绝带 limit 的运行。容器测试 E3、E4 两种情况的结果与说明一致。
   - 没改：
     - "对污染敏感"仍然只看两次判定的档位是否不同，d 离档位边界近时噪声就能触发（上一轮 B6）；
     - 命中仍只有宽档（任一 13-gram）一种，用于 exclude；
     - bootstrap 不核对 exclude 文件来自哪次运行、哪个脚本版本；
     - HellaSwag 的 WikiHow 子集没有单列。
   - 草稿把上一轮重要 4 写成"all adopted"，应如实写成部分采纳。至少建议同时报告干净题与全部题之间 d 的差及其配对 bootstrap 区间，作为"敏感"标签的旁证。
2. **`_implementation()` 在实例上仍会打出 "unknown (Func)"。**
   - kernels 0.19.3 的 `Func.forward` 闭包里只有 `func`（也就是 transformers 的 wrapped），真正要找的 implementation 和 torch_function 还要再往下一层。
   - 容器测试 G1：用仿照 `_create_func_module` 的对象试，普通函数能得到实现名，Func 对象只得到 "unknown (Func)"。
   - 只影响信息字段。修法：某个候选的 nonlocals 里有 `func` 时，再对它取一次闭包。草稿里"能读到时就读闭包"这句目前做不到。
3. **`env -i` 会清掉 LD_LIBRARY_PATH。**
   - 如果镜像靠这个变量找到 libcuda 或 CUDA 库（有些镜像设成 /usr/local/nvidia/lib64），在 env_0900.sh 里 `torch.cuda` 或 Triton 会初始化失败。我从 contents API 看不到 /etc 或进程环境，没法核实。
   - 失败会是响的（verify 在 mem_get_info 处报错），不会悄悄出错。
   - 建议在导出之前，通过 env_0900.sh 跑一次很短的 `torch.cuda.is_available()` 加一个 Triton kernel 编译试试；需要的话把原环境里的 LD_LIBRARY_PATH 原样写进 env_0900.sh。Triton 编译启动器还需要 PATH 里能找到 gcc 和 ldconfig；/usr/bin 和 /sbin 都在 PATH 里，训练时也编译过，应该没问题。
4. **用户改线的窗口还剩冒烟这一点。** 判据对已经排在冒烟之后、其他全量之前，主要问题解决了。但冒烟的 NAME.log 和 results JSON 里仍有 22889 和 DataDecide-530M 在 arc_easy、lambada 上各 200 题的 acc，而 (6) 仍允许在 28612 或 DataDecide-300M 出分之前改线。信息量不大；最干净的做法是写成"从第一个冒烟输出起锁线"，或者写明冒烟的结果表不读。
5. **run 脚本的"记录哈希和 model_args"打到了 run 脚本自己的标准输出。** 那一行 `echo "run_cloze_0900.sh <sha>, env_0900.sh <sha>, model_args …"` 不在 `$O/$NAME.log` 里，调用者不重定向就只留在终端上。建议写进 NAME.log 的开头，或者单独写一个 NAME.meta。
6. **precheck 记录和目录内容没有绑定。**
   - 记录的文件名只由路径决定，内容里也不记 config.json 和分词器文件的哈希，run 脚本只看 ok、是否加特殊符号、tokenizer 参数这几项。
   - 草稿 (11) 计划删掉 DataDecide-530M 的转换件、以后在同一路径重新生成：那时旧的 precheck 记录会被直接沿用。转换是确定性的，大概无害，但脚本分不出来。
   - 建议 precheck 记下 config.json 和分词器文件的 sha256，run 脚本对比。
7. **磁盘和措辞。**
   - 草稿写 09:19 的剩余空间是 6,808,829,952 B（6.34 GiB，来自终端里的 df）。我上一轮从半尺寸截图读成约 6.0 GB，读错了一位，以主智能体的数字为准。
   - 按 5.5 GiB 的导出门槛推算：导出 22889 后约剩 4.4 GiB；删掉 DataDecide-530M 转换件后约 6.6 GiB，可以导出 28612；以后每次导出前都要先删上一个。约 17 次运行的 samples 累积约 1–1.5 GB（推测）后，5.5 GiB 这条线在后期会卡住，要预先安排压缩描述性运行的 samples，或者在那之前请用户批准删 Pythia step2000 和 step3000。
   - 第一条的 DD530LOG 占位符应填 2eb33ac05ac5ba0d。
   - 我用 6 × 非嵌入参数 × token 粗算过：我们约 0.46B × 30B，DataDecide-530M step32500 约 0.4625B × 29.8B，都约 8.3e19 FLOPs。草稿 (5) 说两者算力"about the same"，成立；报告里要把这个算式写出来。

## 三、容器里的测试（纯 Python；torch 和 transformers 用存根；/tmp/rt0930/）

- 语法：`bash -n` env_0900.sh 和 run_cloze_0900.sh 通过；7 个 .py 文件 `py_compile` 通过（编译产物在 /tmp/rt0930/r3/pyc）。`env_0900.sh 2 true` 在参数检查处就拒绝（退出码 2），没有执行到 mkdir。precheck 的输出文件名规则与 run 脚本的 `tr '/' '_'` 结果一致（都是 `_root_autodl-tmp_exports_lm05b_22889`）。
- E bootstrap：
  - E1：真实格式（model_args 是字典），被拒绝，退出码 2，见阻断 1。
  - E2：在测试专用的补丁副本里让 strip_model 能处理字典之后，其余逻辑正常：8 项判定与上一轮的数字相同（d −0.7359，下界 −1.7802，near parity）；去掉 BoolQ 的 7 项 d 为 −0.4085；BoolQ 答 yes 的比例两边分别是 0.504 和 0.513；带 exclude 与不带时，全量结果完全相同。
  - E3：exclude 让 boolq 一题不剩、hellaswag 去掉一半时，boolq 退出比较，用剩下 7 个任务，得到 "not sensitive"。
  - E4：exclude 让 5 个任务各只剩 50 道干净题时，得到 "not computable"（只剩 3 个任务）。
- F 冒烟：
  - F1：batch 1 对 32、两份结果完全相同，PASS。
  - F2：arc_easy 一题在两次运行中金答案的边距分别为 +1e-3 和 −6e-4，对错翻转，记为近似平局，PASS。
  - F3：一题边距很大却翻转，FAIL。
  - F4：两次 batch 都是 1，拒绝（退出码 2）。
- A′ 证据行：用 v3 modeling 原文件，环境变量按 env_0900.sh 设置，用真 tqdm，检查代码从新 run 脚本里原样抽出。
  - 没有回退警告的日志和带回退警告的日志都通过（上一轮第一种情况会失败）。
  - 环境不同（只设了 USE_HUB_KERNELS）时，报 "first-call line shows another environment"，返回 1。
  - 首次调用行的 env 字段是 `USE_HUB_KERNELS:NO,TRITON_F32_DEFAULT:ieee,FLA_TRIL_PRECISION:ieee,NVIDIA_TF32_OVERRIDE:0,TRITON_CACHE_DIR:/root/autodl-tmp/tmp/triton_0900`，与 run 脚本检查的前缀一致。
- G1：`_implementation` 对仿照 kernels 的 Func 对象返回 "unknown (Func)"（次要 2）。

## 四、改动逐项复核（对应上一轮的重要 1–5 和次要 1–10）

- 重要 1 改线：判据对排在冒烟之后、其他全量之前，已改；残留见次要 4。
- 重要 2 精度：
  - env_0900.sh 加了 FLA_TRIL_PRECISION=ieee 和新的 TRITON_CACHE_DIR（实例上还不存在）。按上一轮读到的 chunk_fwd_intra.py L35–43，设了这个变量以后 SOLVE_TRIL 的精度取 'ieee'；USE_RECURSIVE_DOUBLING 也随之为假。已改。
  - verify 检查这两个变量，run 脚本检查首次调用行的 env 字段。
- 重要 3 环境：
  - verify、precheck、CLI 都经 env_0900.sh 用 `env -i` 加固定变量表启动，都用 `python -I`（verify 和 precheck 会检查 `sys.flags.isolated`）。
  - run 脚本逐文件核对导出目录：文件集合必须等于导出记录加上 lm05b_export.json 和 verify_0900.json，每个哈希等于导出记录，verify 记下的 files_sha256 等于导出记录，export_info_sha256 等于当前的 lm05b_export.json。
  - verify 在初始化 CUDA 之前按 UUID 查计算进程（L131 早于 L134 的 mem_get_info），不会把自己算进去。
  - 已改；风险见次要 3。
- 重要 4 污染：部分改（次要 1）。
- 重要 5 证据行：两行 print 都以换行开头，正则去掉了行首锚定，首次调用行必须恰好一条，还要核对 env 字段。已改（A′）。
- 次要 1：kernelize 不会绕过下限的说明已写进草稿；`_implementation` 仍拿不到实现名（次要 2）。
- 次要 2：改用 NVIDIA_TF32_OVERRIDE=0，去掉了 modeling 里的 cudnn 设置。已改。
- 次要 3：截断数每次调用都 `.item()` 累加到 CPU，退出时不再读 CUDA 张量。已改。
- 次要 4：采样子进程加了 trap，precheck 改为必需，哈希也记了（但没进 NAME.log，见次要 5）。
- 次要 5：导出门槛改成 5.5 GiB；后期的余量见次要 7。
- 次要 6：冒烟改了近似平局规则，并核对同一模型、limit 相同、batch 1 对 32、任务版本相同。已改（F）。
- 次要 7：bootstrap 加了设置一致性检查，但字典形式出错（阻断 1）。
- 次要 8：措辞已改；DD530LOG 占位符还没填。
- 次要 9：7 项均值和 BoolQ 答 yes 比例作为描述性数字加上了。已改（E2）。
- 次要 10：verify 发现 GPU 上有计算进程就拒绝。已改。

## 五、计划复核与改进建议

- 修好阻断 1（几行代码，加一次真实格式的测试）以后，脚本和登记就能支撑 framing (c) 的英文判定。剩下的都是次要问题，不影响判定的计算。
- 建议顺序：
  1. 修 bootstrap，用 12-25 结果文件的副本测试，重新钉哈希。
  2. 顺手修次要 2（`_implementation` 再往下一层）、次要 5（哈希写进 NAME.log）、次要 6（precheck 记文件哈希）；草稿里写明次要 1 的部分采纳情况，并填上 DD530LOG。
  3. 在实例上通过 env_0900.sh 先跑一次很短的 CUDA 和 Triton 自检（次要 3）。
  4. 然后按草稿执行：precheck，导出 22889，verify，冒烟，删 DataDecide-530M 转换件，导出 28612，verify，判据对，后面依次进行。
- 这几处改动范围都很小：阻断 1 的修复请再给红队看一眼，其余几项不必专门复审。

## 六、没能核实的

- 实例上的镜像是否依赖 LD_LIBRARY_PATH 找 CUDA 库（次要 3）。
- fla 读 FLA_TRIL_PRECISION=ieee 之后的实际数值效果，要在 GPU 上跑 verify 才看得到。

## 补看（10:25–10:28，主智能体按阻断 1 修改之后；没有读实例，只在容器里测）

- 结论：**阻断 1 已修好；没有新的阻断，也没有重要问题；新增次要 1 条**（bootstrap 不检查 exclude 文件里的 controls_ok）。
- 版本（sha16）：

  | 文件 | sha16 |
  |---|---|
  | bootstrap_0900.py | ce68a8e8373abe0d |
  | check_0900_contam.py | 90fe99d80ee8114b |
  | modeling_lm05b_floor.py | 0ce60d643df5da08（等于 export 里钉的 MODELING_SHA16） |
  | export_floor_0900.py | 4127532f8185527b |
  | run_cloze_0900.sh | a1de4cdad6cbdfe6 |
  | precheck_0900.py | 1119843fb06ee5d7 |

  smoke、verify、env_0900.sh 和草稿（07fc5f3f7e1f76e1）这次没有变。`bash -n` 和 `py_compile` 都通过。
- **阻断 1 的复测：**按实例上 12-25 结果文件的格式造运行：model_args 是字典，batch_size 是字符串 "32"，limit 为 null，versions 每个任务 1.0，lm_eval_version "0.4.13"。
  - 28612 对 DataDecide-300M（两个不同的模型）能出判定：d −0.7359，下界 −1.7802，near parity，与上一轮假数据上的数字相同。
  - 只差 dtype（float16）时拒绝，退出码 2。
  - 只差 batch（"1" 对 "32"）时拒绝，退出码 2。
  - 参照多一个 tokenizer 键（Pythia 那样）时，这个键被去掉，照常出判定。
- **exclude 来源核对：**
  - 新版污染脚本写出每个任务的 doc_hash_sha256（按 doc_id 排序、用换行连接），算法与 bootstrap 的 `hash_digest` 相同，bootstrap 接受。
  - 改掉一个任务的摘要，或者整项去掉（旧格式），bootstrap 拒绝。
  - 污染脚本的对照在修正过的存根上：正对照 50/50 命中，负对照 0/50 命中，结果 ok。
- **`_implementation`：**对仿照 kernels 0.19.3 `_create_func_module` 的 Func 对象，在 cuda 上找到 fla 实现，在 cpu 上找到 torch 参考实现；普通函数照旧。
- **precheck 文件哈希：**把 run 脚本里的比较代码原样抽出来，配上 precheck 自己的 folder_sha 测试：目录不变时通过；只改写 verify_0900.json 时不受影响（这个文件被排除）；权重文件变了就拒绝，退出码 1。
- **run 脚本：**开头两行（脚本和 env_0900.sh 的哈希、model_args）用 tee 写进 NAME.log，lm-eval 的输出改为追加。输出检查读整个日志，开头两行不含 `[lm05b_floor]`，不影响证据行检查。
- **新增次要：**bootstrap 不检查 exclude 文件里的 `controls_ok`。
  - 对照失败时，污染脚本退出 1，但 JSON 照写（controls_ok 为 false），bootstrap 照样接受，并给出"敏感与否"的结论。容器测试：把 controls_ok 改成 false，bootstrap 仍返回 0；修正存根之前那次对照真失败了的文件也被接受了。
  - 登记写的是"对照不过就不用这次扫描"，目前只能靠人遵守。建议 bootstrap 要求 `controls_ok is True`。
- **第二节次要的现状：**
  - 已改：2（`_implementation`）、5（写进 NAME.log）、6（precheck 绑定文件哈希）。
  - 部分改：1（加了来源核对；"敏感"仍只看档位变化，命中仍只有一档，WikiHow 子集仍没单列）。
  - 未改：3（LD_LIBRARY_PATH 要在实例上自检）。
  - 待草稿更新后再看：4（锁线措辞）、7（DD530LOG、后期磁盘）。主智能体说会改，但草稿的哈希还没变。
