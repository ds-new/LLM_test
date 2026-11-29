# arl_data NOTES（进度记录；被打断后以此为准）

## 2026-11-26 预研阶段（云端，未上机）
- [x] 读 ARL_BRIEF.md、slime examples/retool（README、rl_data_preprocess.py、sft_data_processing.py、generate_with_retool.py、两个 .sh）、slime/utils/data.py
- [x] ModelScope 资源核实（网页搜索/抓取；ModelScope 页面是 JS 渲染，抓取只拿到标题/描述，文件清单与大小拿不到 → 大小取自 HF 同名仓库，标"未在 ModelScope 核实"）
- [x] 云端 shell 访问 modelscope.cn / huggingface.co / hf-mirror.com 均失败（HTTP 000），按纪律不再重试
- [x] 脚本：download.py / download_all.sh / prep_retool.py / prep_spider.py / spider_exec.py
- [x] SPIDER_EVAL_SPEC.md、DATA_PLAN.md
- [x] 单元测试（tests/，纯标准库，自造 SQLite 库）
- [ ] 上机：先 `python3 download.py probe` 看 ModelScope 上 yuchen/Spider 的真实文件清单（头号未决）

### 结果（2026-11-26）
- 单元测试 43 个全部通过（`python3 -m unittest discover -s tests`，Python 3.13，sqlite 3.53；机器上需 Python ≥3.9）
- ModelScope 有：Qwen/Qwen3-4B-Instruct-2507、AI-ModelScope/ReTool-SFT、open-r1/DAPO-Math-17k-Processed、AI-ModelScope/aime_2024、HuggingFaceH4/aime_2024、yuchen/Spider（内容未知）、seeklhy/OmniSQL-datasets（22.2GB 备选）
- ModelScope 无：font-info/qwen3-4b-sft-SGLang-RL、zhuzilin/*、BytedTsinghua-SIA/DAPO-Math-17k、Spider test-suite 库
- 参考代码已 clone 到 /tmp/ext（test-suite-sql-eval、spider、OmniSQL；临时，可丢）
- 下一步：上机 probe yuchen/Spider → 报告决策智能体

## 2026-11-26 上机执行（中断）
**现状：机器约 11:27 起连不上（决策智能体通知：Jupyter 接口全部返回 AutoDL 代理的 404）。已按指令停止一切上机尝试，没有重试。**
我最后一次成功访问机器：机器时间 **11:20:54**（`date` 输出）。

### 已完成
1. 脚本传到机器 `/root/autodl-tmp/arl/datakit/`：用 base64 分 3 块传，每块 md5 一致，`dk.tgz` md5 `03759cd9…8166`，与云端一致。机器上跑 unittest 43/43 OK。
   - `download.py` 在机器上改过一处（适配新版 CLI，见第 4 条）；云端副本改了同样的地方，md5 都是 `b38f23f4…1e2b`。
   - 另外传了 `inspect_onmachine.py`（md5 `fb84b4ad…9b72`）和 `probe_rest.sh`。
2. 基础环境（/root/miniconda3，Python 3.12.3）的 pip 安装情况：
   - **modelscope 1.40.3 已装好**（另带 modelscope-hub 0.7.2）；**pyarrow 26.0.1 已装好**。torch 仍是 2.8.0+cu128，没被动过。
   - **transformers 安装没完成**：11:20 时 pip 还在下载 tokenizers，以 `setsid nohup` 在后台跑，日志 `state/data/pip_transformers.log`。如果机器重启，这个进程已经没了；如果没重启，状态未知。
   - pip 镜像的情况：aliyun 返回 403 或域名解析失败，tencent 返回 000，pypi.org 返回 000；tsinghua 能连但极慢（6 MB 的 wheel 一直下不完）；**华为云 `https://repo.huaweicloud.com/repository/pypi/simple` 能用**（要加 `--trusted-host repo.huaweicloud.com`）。
3. 远端文件清单探测（REST 接口能用：`/api/v1/models/<repo>/repo/files?Revision=master&Recursive=True`、`/api/v1/datasets/<repo>/repo/tree?...`），结果见 `onmachine/DATA_FACTS.md`。
   - **yuchen/Spider 不完整**：只有 `dev.json`、`train_spider.json`、`README.md`、`Spider.py`（0 B）、`.gitattributes`，**没有 database/、.sqlite、tables.json、train_others.json** → 按指令**没有下载**，等决策。
   - ModelScope 上带库文件的 Spider 只找到 `seeklhy/OmniSQL-datasets`（单个 `data.zip`，22,214,530,701 B），没有下载。`xlangai/spider` 只有问题、不带库。
4. modelscope 1.40 的 CLI 写法是 `modelscope download [--repo-type model|dataset] [--local-dir D] repo_id`，旧写法 `--model`、`--local_dir` 已经不能用。`download.py` 已改成先用新写法，命令行参数报错（退出码 2）时再回退到旧写法。
5. 下载与校验（启动方式：`cd datakit && MODELSCOPE_CACHE=/root/autodl-tmp/arl/cache/modelscope setsid nohup python3 download.py download dapo_openr1 aime_ms retool_sft qwen3_4b_instruct > state/data/download_run1.out &`）：
   - open-r1/DAPO-Math-17k-Processed → `data/raw/DAPO-Math-17k-Processed/`：7 个文件，12,518,174 B，校验 ok，34,796 行（all/en/cn 三个子集合计）。
   - AI-ModelScope/aime_2024 → `data/raw/aime_2024_ai-modelscope/`：4 个文件，41,641 B，校验 ok，30 行。
   - AI-ModelScope/ReTool-SFT → `data/raw/ReTool-SFT/`：4 个文件，5,098,447 B，校验 ok，2,000 行。
   - 这三项第一次校验因为当时还没有 pyarrow 记成 ok=False，装好 pyarrow 后在 11:17 重跑 `download.py verify`，全部 ok，并写了 `.arl_complete.json` 标记。
   - **Qwen/Qwen3-4B-Instruct-2507 → `models/Qwen3-4B-Instruct-2507/`：没下完。** 11:20:54 时的进度：
     - 小文件全齐（config、tokenizer.json、tokenizer_config.json、vocab、merges、index）；
     - shard3 已完成（99,630,640 B）；
     - shard1 `.incomplete` 2,563,373,828 / 3,957,900,840；
     - shard2 `.incomplete` 2,007,922,110 / 3,987,450,520。
6. `prep_retool.py` 已经跑完（11:17），输出在 `data/retool/`：
   - dapo-math-17k.jsonl：17,398 行（与 HF 上 zhuzilin 版一致，没有重复）；
   - aime-2024.jsonl：30 行，DAPO 模板从数据里切出来，和内置常量完全相同；
   - ReTool-SFT.parquet：2,000 行。
7. 聊天模板的提取和渲染已完成（用 jinja2；transformers 和 tokenizers 当时还没装上，所以没做"tokenizer 能加载"那一项）。机器上的文件在 `state/data/onmachine/{chat_template.jinja,CHAT_TEMPLATE_FACTS.md,DATA_FACTS.md}`，云端副本在 `onmachine/`。

### 观察到的下载速度
- ModelScope 下载 Qwen：11:09–11:14 大约 5–10 MB/s；11:15–11:18 两个分片合计大约 6–7 MB/s；**11:20 降到不足 1 MB/s**（shard1 30 秒只涨了约 23 MB）。同一时间环境智能体在 pip 安装 torch 2.13，两边抢带宽。决策智能体告诉我，之后实例下行降到约 10 KB/s。
- ModelScope 下小文件也会卡住，一次大约 1 分钟（例如 ReTool-SFT 4 个文件用了 69 秒）。

### 机器上的后台进程（11:20 时；机器重启后都不在了）
- `download.py download ... qwen3_4b_instruct`，以 setsid nohup 启动，正在下 Qwen；
- `pip install transformers`（华为云镜像），以 setsid nohup 启动。

### 恢复后从哪里继续
1. 先看机器还活着的情况：`pgrep -af "download.py|modelscope|pip install"`、`df -h /root/autodl-tmp`、`ls -la models/Qwen3-4B-Instruct-2507/`。
2. 如果下载进程不在了：原样重跑
   `cd /root/autodl-tmp/arl/datakit && MODELSCOPE_CACHE=/root/autodl-tmp/arl/cache/modelscope setsid nohup python3 download.py download qwen3_4b_instruct > /root/autodl-tmp/arl/state/data/download_run2.out 2>&1 < /dev/null &`
   - 三个数据集已经有 `.arl_complete.json` 标记，重跑时会跳过（不加 `--redownload` 的话）。
   - modelscope 遇到 `.incomplete` 文件按理会断点续传，但**未验证**。如果它从 0 开始重下，最多也就多下约 4.5 GB，数据盘放得下。
3. 下完后跑 `python3 download.py verify qwen3_4b_instruct --deep`（会检查 safetensors 头部和分片齐全；`--deep` 需要 transformers）。transformers 不在的话，先用华为云镜像重装：`python3 -m pip install transformers -i https://repo.huaweicloud.com/repository/pypi/simple --trusted-host repo.huaweicloud.com`。装好后再跑 `python3 inspect_onmachine.py --what model`，这次会用 apply_chat_template 交叉核对，并打印 tokenizer 的词表大小和特殊 token 的 id。
4. `prep_retool` 不用重跑。
5. Spider：等决策智能体定方案（OmniSQL 22 GB，或 hf-mirror 并经人类同意）。拿到完整的库以后：`download.py extract-spider --from <src>` → `prep_spider.py`。注意 OmniSQL 的压缩包加上解压出来的 Spider 部分，可能超过 35 GB 的预算线（目前已用约 4.3 GB，Qwen 下完约 8 GB）。

## 2026-11-26 恢复（无卡模式，0.5 核 / 2 GB，数据盘 200 G，入站约 2.4 MB/s 共享）
- 11:34 机器可达；之前的下载和 pip 进程都已不在。modelscope 1.40.3 与 pyarrow 26.0.1 仍在基础环境里。
- 11:35 重新启动 Qwen 下载（`download_run2.out`，pid 1716）。**确认是续传**：.incomplete 文件从原来的大小继续变大，没有从 0 重下（shard1 2,563M→2,614M，shard2 2,009M→2,552M，11:40 时）。
- data.zip 的 Range 支持：resolve 链接先 302 到 `cdn-lfs-cn-1.modelscope.cn`（签名 URL，带 auth_key），CDN 返回 `206 Partial Content`、`Accept-Ranges: bytes`，文件总大小 22,214,530,701。尾部 EOCD 签名正确，是 zip64（条目数 0xffff、偏移 0xffffffff）；**中央目录大小 60,549,809 B**（约 60 MB，要整块取下来解析）。
- 新脚本 `remote_zip.py`（只用标准库）：Range 文件对象配 4 MB 预读缓存，交给 zipfile；成员按 header_offset 排序后逐个流式写到 .part 再改名；可重复运行；签名 URL 过期（403/404/410）时自动重新解析。本地用自造的 zip 测过：取回的字节数约等于所需成员的压缩大小。
- 11:37 在后台启动 `remote_zip.py list`（pid 1854）列 spider 成员，输出到 `state/data/omnisql_list.out` 和 `omnisql_spider_listing.json`。
- `remote_zip.py` 改了三处（云端与机器的 md5 都是 `e36ae5d0…b3b50f`）：
  - 每次 Range 请求最多 4 MB，卡住时只损失一块；
  - 解析签名 URL 时带重试（modelscope.cn 偶尔超时）；
  - 新增 `--include` 通配，只取匹配的成员。
- **11:56 中央目录读取完成**（拉取 60,550,069 B，共 18 次请求，未缓存，各次 Range 都是 206）。data.zip 共 **352,430 个成员**，其中 `/spider/` 下 **5,316 个，压缩 223.4 MB，解压后 1,906.9 MB**。分布：
  - `database/`：566 个成员，压缩 98.1 MB，解压 879.5 MB。**其中 .sqlite 正好 166 个，对应 166 个库，每个库目录都有 .sqlite**；这 166 个 .sqlite 压缩 53.8 MB，解压 473.4 MB。其余成员是 csv、sql、schema 之类。
  - `test_database/`：735 个成员，压缩 105.2 MB。其中 .sqlite 206 个（206 个库），压缩 59.1 MB，解压 491.8 MB。
  - `db_contents_index/`：4,002 个成员，压缩 14.8 MB（OmniSQL 自己建的索引，不需要）。
  - JSON：`train_spider.json`（24.9 MB）、`train_others.json`（8.5 MB）、`dev.json`（3.6 MB）、`tables.json`（0.8 MB）、`test.json`（7.8 MB）、`test_tables.json`；另有 `*_gold.sql`、`train_spider_enhanced_with_cot.json`（32.7 MB）、README.txt。
  - 清单在机器上：`state/data/omnisql_list.out`、`state/data/omnisql_spider_listing.json`。
- 建议的取法（**等决策智能体确认后再执行**）：
  `python3 remote_zip.py extract "$U" --filter /spider/ --include 'data/spider/database/*/*.sqlite' --include 'data/spider/*.json' --include 'data/spider/*.sql' --include 'data/spider/README.txt' --exclude 'data/spider/train_spider_enhanced_with_cot.json' --dest /root/autodl-tmp/arl/data/spider_raw/omnisql`
  - 预计压缩约 57 MB，落盘约 520 MB；按目前约 0.5–1 MB/s 的份额，需要几分钟。
  - 可选再加 `test_database/*/*.sqlite`，多 59 MB（压缩）/ 492 MB（解压）。
- Qwen 在 11:58 还差约 23 MB（shard2 3,964,036,605 / 3,987,450,520，shard1 和 shard3 已完成）。
- **sha256 校验已在后台挂好**：`datakit/qwen_sha256.sh` 等下载进程 1716 退出后，自动用 `nice sha256sum -c` 对照 ModelScope REST 清单里的 Sha256（期望值存于 `state/data/qwen_expected.sha256`），结果写到 `state/data/qwen_sha256.out`，最后一行 `SHA_RC=0` 表示通过。
  - 注意：SDK 探测文件 `probe_qwen3_4b_instruct.json` 里的 sha256 是空的（字段名不同），所以 `download.py verify` 只核对了大小和 safetensors 头部；以 sha256 脚本的结果为准。
- 带宽：11:55 实测 eth0 入站 2,380 KB/s，已经打满，我两路下载大约分到 0.5–1 MB/s。
- **11:59:25 Qwen 下载完成**：14 个文件，8,060,918,292 B，与远端清单逐个文件大小一致；3 个 safetensors 头部检查通过（`download.py verify` ok=True）。11:59:32 后台 sha256 开始，结果看 `state/data/qwen_sha256.out`（`SHA_RC=0` 表示通过）。
- **等待中**：决策智能体确认 Spider 取哪些成员后再 extract。没有任何 spider 提取进程在跑。
- **12:04:41 Qwen 的 sha256 全部通过**（SHA_RC=0，3 个分片都是 OK）。
- 12:01 按 D5 开始取 Spider（`datakit/extract_spider.sh`，日志 `state/data/extract_spider.out`）。中央目录第二次读取，前几分钟带宽被挤到约 0.1 MB/s，之后恢复到约 1.4–4 MB/s。**12:06:35 完成**，EXTRACT_RC=0：382 个成员，共 52 次请求、取回 203 MB，没有残留的 .part 文件。
  - 落盘位置：`/root/autodl-tmp/arl/data/spider_raw/omnisql/data/spider/`（database 452M，test_database 470M）。
  - 另外下载了 yuchen/Spider 的 dev.json 和 train_spider.json 到 `data/raw/spider_ms_yuchen/`，只用来比对。
- 校验（`datakit/check_spider_files.py` → `state/data/spider_file_check.json`）全部通过：
  - 条数：train_spider 7000、train_others 1659、dev 1034、test 2147；schema 数 tables.json 166、test_tables.json 206。
  - 166 + 206 个 .sqlite 的文件头和大小全部正确；各 json 引用的库都存在；train、dev、test 两两之间没有共用的库。
  - 与 yuchen 的 dev.json、train_spider.json 字节级完全一致。
  - 详细数字和 sha256 见 `onmachine/DATA_FACTS.md`。
- 12:07 数据盘已用 12G / 200G。机器上本项目没有后台进程了。
- **有卡阶段待办**：
  - 跑 `prep_spider.py --spider-dir /root/autodl-tmp/arl/data/spider_raw/omnisql/data/spider`。
  - 现在的 `prep_spider.py` 只处理 train 和 dev，**还不会处理 test.json、test_database、test_tables.json**；要按 D5（test 只用于最终一次性评估）加一个 test 分支：只做标注、不剔除，和 dev 的做法一样。
  - 补装 transformers，跑 `verify --deep` 和 `inspect_onmachine.py --what model`。
- 云端新增或修改的文件：`remote_zip.py`（md5 `e36ae5d0…`）、`check_spider_files.py`（md5 `d311ec5f…`），与机器上的副本一致。

## 2026-11-26 云端：prep_spider.py 加 test 分支（未上机）
- 改动见 DATA_PLAN.md §8。`prep_spider.py` 的 md5 为 `dc6948a7…`。
- 测试：
  - `tests/fixtures.py` 的 `build_fake_spider(root, with_test=True)` 会生成 test_database，其中有一个与 database/ 同名但内容不同的库，还有出错、空结果、重复、缺库的条目。
  - 新增 `tests/test_prep_spider_test_split.py`，7 个测试，其中一个直接调用 `../sqlrl/sqlrl_config.resolve_db_path`，验证 eval 能找到库。
  - **全部 50 个测试通过。**
- 待做：有卡开机后同步到机器 `datakit/` 的文件有 `prep_spider.py`、`tests/fixtures.py`、`tests/test_prep_spider_test_split.py`；同步后先跑 unittest，再跑 §8 的命令。

## 2026-11-26 13:13 起：克隆实例 3c7k-d131a3e7（有卡）
- 抽查克隆结果，全部完整：
  - Qwen 目录 14 个文件，共 8,060,918,292 B，与原机一致；
  - spider_raw/omnisql 下 database/ 166 个、test_database/ 206 个 .sqlite；
  - ReTool 数据：dapo 17,398 行、aime 30 行、SFT 2,000 行；
  - datakit 里其余脚本的 md5 与云端一致。
- 同步到机器 datakit 的文件：`prep_spider.py`（md5 dc6948a7）、`tests/fixtures.py`、`tests/test_prep_spider_test_split.py`。在机器上跑单元测试：50 个通过、1 个跳过（机器上没有 ../sqlrl，所以跳过了 eval 解析库路径那一项）。
- 13:15 全量清洗：`setsid nohup nice -n 5 python3 datakit/prep_spider.py --spider-dir .../omnisql/data/spider --out-dir /root/autodl-tmp/arl/data/spider_clean`，日志 `state/data/prep_spider.log`，单进程，用时 19.4 s。
  - 输出：`/root/autodl-tmp/arl/data/spider_clean/`（报告 `CLEAN_REPORT.md`、`clean_report.json`）。
  - 结果和异常见 onmachine/DATA_FACTS.md 的「Spider 清洗结果」。
- 13:2x 按 D6、D7 重跑：
  - `prep_spider.py` 新增 `--val-max-empty-frac`（默认 0.3），md5 5a146d39；新增测试 `tests/test_val_empty_rule.py`（4 个用例）。云端 54 个测试全部通过；机器上 54 个通过、1 个跳过（没有 ../sqlrl）。
  - 旧输出改名为 `data/spider_clean_v1_with_train_others/`，没有删除；新输出在 `data/spider_clean/`，日志 `state/data/prep_spider_v2.log`。
  - 结果见 DATA_FACTS「Spider cleaning v2」：
    - train 6,271 条（非空 6,037）、val 716 条（非空 696）、dev 1,034 条（非空 985）、test 2,147 条（非空 2,093）；
    - val 各库空结果比例最大为 0.167；
    - music_2 被排除出验证集候选，回到训练池。
- 低优先级排查 `\x0crac` 问题：**源数据本来就是这样**，转换后与 open-r1 原始数据逐行完全一致（17,398 条），没有改数据。各数据集的计数见 DATA_FACTS 的「Control characters」一节。扫描脚本留在机器上：`datakit/_ctrl.py`。
