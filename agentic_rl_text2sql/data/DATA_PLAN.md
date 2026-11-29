# DATA_PLAN（arl_data，2026-11-26，预研阶段，未上机）

"核实"的含义：**页面存在**是指用网页搜索或抓取在 modelscope.cn 上找到了这个仓库的页面。ModelScope 页面靠 JS 渲染，抓取只能拿到标题和描述，拿不到文件清单、大小和许可。表里的**大小和许可都来自 Hugging Face 上的同名或源仓库**，并注明来源；上机后用 `download.py probe` 取 ModelScope 的真实文件清单再确认。云端 shell 连不上 modelscope.cn、huggingface.co 和 hf-mirror.com（HTTP 000），按纪律没有反复重试。

## 1. 资源清单

| # | 名称 / 用途 | ModelScope 仓库 | 大小（来源） | 许可（来源） | 核实情况 |
|---|---|---|---|---|---|
| 1 | Qwen3-4B-Instruct-2507：第 2 步的初始模型；第 1 步做 SFT 时的底座 | [`Qwen/Qwen3-4B-Instruct-2507`](https://www.modelscope.cn/models/Qwen/Qwen3-4B-Instruct-2507) | 8.06 GB，3 个 safetensors 分片，分别为 3.96 GB、3.99 GB、99.6 MB（[HF tree](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/main)） | Apache-2.0（HF） | 页面存在 ✔；大小未在 ModelScope 上核实 |
| 2 | ReTool 的 SFT 模型 `font-info/qwen3-4b-sft-SGLang-RL` | **ModelScope 上没找到**（按名字、`font-info`、`SGLang-RL` 都搜过） | 8.84 GB，2 个分片，分别为 4,862,372,272 B 和 3,960,522,232 B（[HF commit 50ce0e6](https://huggingface.co/font-info/qwen3-4b-sft-SGLang-RL/commit/50ce0e6d8b3db381617e646188b0ec4b665ae0c8)） | HF 页面上没写 | ✘ 不在 ModelScope 上 → 见 §4 |
| 3 | ReTool-SFT 数据：自己做 SFT 时用 | [`AI-ModelScope/ReTool-SFT`](https://www.modelscope.cn/datasets/AI-ModelScope/ReTool-SFT)（看名字是 HF `JoeYing/ReTool-SFT` 的镜像，未确认） | HF 上 2,000 行、5.1 MB，只有一列 `messages`（[HF](https://huggingface.co/datasets/JoeYing/ReTool-SFT)） | Apache-2.0（HF） | 页面存在 ✔；内容未核实 |
| 4 | DAPO-Math-17k：ReTool RL 的训练集 | **没有** `zhuzilin/dapo-math-17k`，也没有 `BytedTsinghua-SIA/DAPO-Math-17k`；有 [`open-r1/DAPO-Math-17k-Processed`](https://www.modelscope.cn/datasets/open-r1/DAPO-Math-17k-Processed) | HF 上 12.5 MB，`all` 子集 17.4k 行，另有 `en`、`cn` 子集（[HF](https://huggingface.co/datasets/open-r1/DAPO-Math-17k-Processed)）。对照：zhuzilin 版 17,398 行、10.5 MB（[HF](https://huggingface.co/datasets/zhuzilin/dapo-math-17k/tree/main)）；原版 1,791,700 行、299 MB，有大量重复（[HF](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k)） | 原版 Apache-2.0；open-r1 版 HF 页面上没写 | 页面存在 ✔；要转换（§3） |
| 5 | AIME-2024：ReTool 的评测集 | **没有** `zhuzilin/aime-2024`；有 [`AI-ModelScope/aime_2024`](https://www.modelscope.cn/datasets/AI-ModelScope/aime_2024) 和 [`HuggingFaceH4/aime_2024`](https://www.modelscope.cn/datasets/HuggingFaceH4/aime_2024) | 30 题。H4 版在 HF 上有 id、problem、solution、answer、url、year 几列，81,670 B（[HF](https://huggingface.co/datasets/HuggingFaceH4/aime_2024/blob/main/README.md)） | HF 页面上没写 | 页面存在 ✔；要转换 |
| 6 | **Spider 1.0**：第 2 步的数据（含 SQLite 库） | [`yuchen/Spider`](https://www.modelscope.cn/datasets/yuchen/Spider)（描述为"耶鲁大学跨领域Text-to-SQL数据集"） | **不知道**。官方 `spider_data.zip` 是 206 MB（[HF 转存 HAL-9001](https://huggingface.co/datasets/HAL-9001/spider-databases)，带 sha256） | 官方 CC BY-SA 4.0（[HF xlangai/spider](https://huggingface.co/datasets/xlangai/spider/blame/main/README.md)） | 页面存在 ✔；**是否含 `database/*.sqlite` 没法核实** → 上机后先 probe（头号未决） |
| 6b | Spider 备选：含 Spider 的全量 Text-to-SQL 评测包 | [`seeklhy/OmniSQL-datasets`](https://modelscope.cn/datasets/seeklhy/OmniSQL-datasets/summary)（OmniSQL 官方 README 给的 ModelScope 链接） | 单个 `data.zip` 22.2 GB（[HF tree](https://www.huggingface.co/datasets/seeklhy/OmniSQL-datasets/tree/main)）。按 OmniSQL 脚本，解压后有 `data/spider/{database,test_database,dev.json,tables.json,...}` | Apache-2.0（HF；其中 Spider 部分仍是 CC BY-SA） | 页面存在 ✔；体积大，要决策智能体批准 |
| 7 | Spider test-suite 增强库 | **ModelScope 上没找到** | Google Drive（[taoyds/test-suite-sql-eval](https://github.com/taoyds/test-suite-sql-eval)；OmniSQL README 里另有一个 `test_suite_sql_eval.zip` 的 Drive 链接） | 代码 Apache-2.0 | ✘ → 只做单库执行准确率 |

Spider 官方信息：10,181 个问题、5,693 条不重复的 SQL、200 个库、138 个领域（[arXiv 1809.08887](https://arxiv.org/abs/1809.08887v4)）。HF `xlangai/spider` 是 train 7,000 条、validation 1,034 条，**不含库文件**。官方主页 https://yale-lily.github.io/spider ，下载链接是 Google Drive（`xlangai/spider` 的 `spider.py` 里写的 id 是 `1_AckYkinAnhqmRQtGsQgUKAnTHxxX5J0`）。官方从 2020-11 起把 Test Suite Accuracy 作为正式指标（taoyds/spider README，已 clone 核实）。

## 2. 总下载量与磁盘需求（数据盘 `/root/autodl-tmp`）
| 项 | 大小 |
|---|---|
| 默认 core 组（#1、#3、#4、#5、#6） | 约 8.1 GB + Spider（预计 ≤ 2 GB，压缩包加解压） ≈ **10 GB** |
| 清洗产物（retool jsonl、spider_clean） | < 0.2 GB（每条带 DDL，约 9k 条 × 几 KB，另有标准结果的 sidecar 文件） |
| 可选：经 hf-mirror 取 SFT 模型（#2） | +8.84 GB |
| 可选：OmniSQL data.zip（#6b） | +22.2 GB 压缩包 + 解压出的 Spider 部分（≤ 2 GB 估计）；解压后可以申请删掉压缩包 |
| 别的智能体也会用到的（供参考，不是我下载） | 每个 HF 模型转一份 torch_dist 约 8 GB；Megatron 检查点如果带优化器状态，约 4B × 14 B ≈ 56 GB 一份（估计，未验证） |

`download.py` 在每次下载前检查：如果预计需要的空间超过剩余空间的 70%，就停下来报告（ARL_BRIEF §3）。`MODELSCOPE_CACHE` 和 `HF_HOME` 都放在数据盘上。

## 3. 每个数据集下载后的转换（slime ReTool 例子要的格式）
- 例子里 RL 的参数是 `--prompt-data /root/dapo-math-17k/dapo-math-17k.jsonl --input-key prompt --label-key label --apply-chat-template`，评测是 `--eval-prompt-data aime /root/aime-2024/aime-2024.jsonl`。slime 的 `Dataset` 把 `prompt` 当成消息列表（如果是字符串就包成一条 user 消息），套用 chat template；`label` 原样传给 `reward_func`，再交给 `math_dapo_compute_score(..., strict_box_verify=True)`。
- **dapo**（`prep_retool.py`）：open-r1 版里 `prompt` 是去掉了说明的题目本身，`source_prompt` 才是原始消息列表 → 输出 `{"prompt": source_prompt, "label": reward_model.ground_truth}`。如果下载目录里同时有 all、en、cn 三个子集，只读 all，然后按 user 内容去重。预计 17,398 行（与 zhuzilin 版对齐）。也兼容 zhuzilin 格式和原版格式（原版会按 prompt 去重）。输出到 `data/retool/dapo-math-17k/dapo-math-17k.jsonl`。
- **aime**：`problem`、`answer`（不区分大小写）→ 套上 DAPO 的说明模板（从 open-r1 的 `source_prompt` 里以题目为界切出前缀和后缀，切不出来就用内置常量），`label = str(int(answer))`。输出到 `data/retool/aime-2024/aime-2024.jsonl`，预计 30 行。zhuzilin 版的模板原文没看到，未核实是否完全一致。
- **ReTool-SFT**：和 `sft_data_processing.py` 一样，`messages` 里只允许 user、assistant、system 三种角色，输出 `data/retool/ReTool-SFT/ReTool-SFT.parquet`（需要 pyarrow），预计 2,000 行。
- **Spider**（`prep_spider.py`）：见 §5。

## 4. 不能从 ModelScope 取的东西与建议
1. **ReTool 的 SFT 模型（#2）**。可选做法：
   - (a) **自己做 SFT（推荐，完全走 ModelScope）**：Qwen3-4B-Instruct-2507 + ReTool-SFT（2,000 条）。按例子 `retool_qwen3_4b_sft.sh` 的设置（3 个 epoch、global batch 128）大约 **47 步**，再加一次 HF→torch_dist 转换和一次反向转换。代价：多一个环节要调通（SFT 也正好检验 slime 的训练端），GPU 时间估计不到 1 小时（未实测）。产物与官方 SFT 模型不完全相同，第 1 步只验证安装，这一点没有影响。
   - (b) **经 hf-mirror 从 HF 取**（`ARL_ALLOW_FALLBACK=1 python3 download.py download hf_retool_sft_model`）：8.84 GB，省掉 SFT；但不符合"从 ModelScope 下载"的要求，需要人类同意；AutoDL 上 hf-mirror 能不能连上、速度如何，都未验证。
   - (c) 跳过 SFT，直接用 Instruct 模型跑 RL：README 里说"you can use later model to RL directly and skip SFT"。作为安装检查足够（只要验证工具被调用、日志正常），但工具调用率可能偏低。
2. **zhuzilin 版的 dapo 和 aime**：用 open-r1 版和 AI-ModelScope 或 H4 版转换，见 §3。
3. **Spider test-suite 增强库**：只在 Google Drive 上，取不到就只做单库执行准确率，并在报告里标明。如果人类愿意手动上传 Drive 上的压缩包，可以补上。

## 5. Spider 清洗与划分方案（`prep_spider.py`）
1. 找到同时含 `tables.json`、`dev.json`、`database/` 的目录。逐个检查被引用的库：文件存在、能只读打开、`PRAGMA quick_check` 为 ok；顺便取出 DDL、表数、总行数。
2. train = `train_spider.json`（7,000 条）+ `train_others.json`（1,659 条，来自 6 个旧数据集的库；`--no-train-others` 可以去掉）。库有问题的条目剔除。
3. 去重：键为 (db_id, 小写并压缩空白后的问题)，保留第一条；SQL 不同的重复单独计数（`duplicate_question_conflicting_sql`）。
4. 在只读连接上执行标准 SQL（10 s 超时，10 万行上限）：报错、超时、结果过大的剔除；记下 `gold_is_empty`。dev 一条都不剔除，只做标注。
5. 验证集：**按库留出，库不重叠**。候选只取 train_spider 的库（train_others 的 6 个库风格不同，全部留在 train）。按每个库的题数分成 4 个分位桶，每个桶内用固定种子（20261126）打乱，然后轮流从各桶取库，直到验证集达到候选题数的 10%（大约 14 个库、700 题，上机后以实际为准）。**理由**：Spider dev 的库都不在 train 里，考的是跨库泛化。按题随机划分会把同一个库的表结构和取值泄漏进验证集，高估准确率，用来选模型会偏向记住表结构。分层是为了避免验证集全落在题数很多或很少的库上。
6. 输出到 `data/spider_clean/`：`train.jsonl`、`val.jsonl`、`dev.jsonl`、`train_nonempty.jsonl`、`val_nonempty.jsonl`、`gold_results/<split>.jsonl`、`dropped.jsonl`、`databases.json`、`tables.json`、`CLEAN_REPORT.md`、`clean_report.json`。每条的格式是 slime 能直接读的 `{"id", "prompt": 问题, "label": 标准SQL, "metadata": {db_id, db_path, db_relpath, question, gold_sql, schema_ddl, has_order_by, order_matters_strict, gold_columns, gold_num_cols, gold_row_count, gold_is_empty, gold_result_hash, gold_result（≤50行时内联）, gold_exec_ms, split, source}}`，用 `--input-key prompt --label-key label --metadata-key metadata`（slime 的参数已核实）。

## 6. 上机后的执行顺序
0. 前提：环境智能体已经确认要用的 Python（slime 环境或系统 Python ≥ 3.9）。把 `/home/claude/arl/work/data/` 整个复制到机器的 `/root/autodl-tmp/arl/data_scripts/`（用 Jupyter contents 接口），然后先跑 `python3 -m unittest discover -s tests`（约 2 秒）。
1. `df -h /root/autodl-tmp /`
2. `python3 download.py probe core`（只列文件，不下载，1 分钟左右），看 `state/data/probe_spider_ms.json` 里的 `spider_check.verdict_hint`，**把结果报告给决策智能体**。如果 yuchen/Spider 不完整，由决策智能体选择 6b（OmniSQL）还是 HF 转存。
3. `nohup bash download_all.sh > state/data/download_all.out 2>&1 &`，然后轮询 `state/data/status.txt` 和 `DONE`。只下载 Spider 时可以设 `STEPS="download spider"`；Spider 来源不是默认时设 `SPIDER_SRC=omnisql`（先 `ARL_ALLOW_FALLBACK=1 python3 download.py download omnisql`）。
4. 验收：`download.py verify core --deep`（会用 transformers 加载 tokenizer）、`data/retool/prep_retool_report.json` 里的行数、`data/spider_clean/CLEAN_REPORT.md`。核对预计数字：dev 1,034 条、20 个库；train_spider 7,000 条，train_others 1,659 条；库目录里共 166 个库（发布包里如果带 test，会多一个 test_database，不影响）。然后写 `DATA_REPORT.md`。
5. 如果走 §4 的 (b)，等决策智能体批准后再下载 `hf_retool_sft_model`。

## 7. 风险与未决问题
1. **yuchen/Spider 是否完整、是哪个版本**（2020-06 修正过 dev 约 4% 的标注，2020-08 修正过 tables.json）：要上机 probe。判断办法：`dev.json` 是否为 1,034 条，库是否为 166 个；如果是压缩包，sha256 和 HAL-9001 的 `00636695…121b` 相同就能确认是官方新版。
2. ModelScope 上各仓库的文件结构未知（open-r1 是否分 all/en/cn 子目录，aime 是哪种列名）：转换脚本已经按列名自动识别，识别不了会报错并列出列名，不会静默出错。
3. `modelscope download` 的参数、HubApi 列文件的方法和 REST 接口形状都是凭已知写的，未在云端验证。脚本会把 `--help` 输出存到 `state/data/`，列文件失败时也只是少了逐个文件大小的比对，还有 safetensors 头部、行数、sqlite 的检查。
4. **空结果的题**：train_others 的几个库，以及部分 Spider 库，表是空的，标准结果为空，在奖励上有漏洞。用不用 `*_nonempty.jsonl` 由决策智能体定。
5. 只做单库执行准确率，会高于 test-suite 准确率；和文献对比时要说明。
6. ReTool 例子本身的问题（照抄文档 + 读代码发现，**不归数据智能体改**，转给环境和框架智能体）：
   - 用了 `--apply-chat-template` 之后，`sample.prompt` 已经是套过模板的字符串，`generate_with_retool.generate` 又把它当成 user 内容再套一次 TOOL_TEMPLATE，所以 prompt 里会出现两层 `<|im_start|>`。这是上游行为，"原样跑"时不用改，只在检查轨迹时知道有这回事。
   - 奖励用 `strict_box_verify=True`（只认 `\boxed{}`），DAPO 的说明却要求写 "Answer: …"。没做 SFT 的模型分数可能接近 0，这不代表装错了。
7. 许可：Spider 是 CC BY-SA 4.0，只用于研究、不再分发，没有问题；DAPO 是 Apache-2.0；ModelScope 上各镜像的许可未核实。

## 8. 更新（2026-11-26，D4/D5 之后）：Spider 来源与 test 分支
- Spider 改从 ModelScope `seeklhy/OmniSQL-datasets` 的 data.zip 取，用 HTTP Range 只取需要的部分（`remote_zip.py`）。落盘位置：`/root/autodl-tmp/arl/data/spider_raw/omnisql/data/spider/`。
  - 包含：`database/`（166 个库）、`test_database/`（206 个库）、train_spider、train_others、dev、test、tables、test_tables，以及三个 `*_gold.sql`。
  - 已完成校验，详见 `onmachine/DATA_FACTS.md`。
- `prep_spider.py` 新增 **test 分支**：
  - 读 `test.json`、`test_database/`、`test_tables.json`，做法与 dev 相同：标准 SQL 在只读连接上执行，**只标注、不剔除**，重复题也保留。
  - test 记录的 `metadata.db_path` 指向 `test_database/` 里的库（绝对路径）。test_database 里可能有与 database/ 同名的库，脚本对两者分开处理，不会混用。
  - 输出格式与 dev 完全相同。新增的输出文件：`test.jsonl`、`test_nonempty.jsonl`、`gold_results/test.jsonl`、`test_databases.json`、`test_tables.json`。
  - 现在每个集合（含 dev、test）都会输出 `*_nonempty.jsonl`，内容是标准 SQL 执行成功且结果至少一行的条目。对 dev 和 test 来说这只是报告用的子集，不算剔除。
  - 用 `--no-test` 可以跳过 test 分支；输入目录里没有 test 时也会自动跳过。
  - 新增的 test 分支不影响 train、val、dev 的输出：有没有 test 分支，这三份逐条一致（`gold_exec_ms` 计时字段除外），已有测试覆盖。
- **新命令行**（有卡开机后执行）：
  ```
  python3 /root/autodl-tmp/arl/datakit/prep_spider.py \
      --spider-dir /root/autodl-tmp/arl/data/spider_raw/omnisql/data/spider \
      --out-dir /root/autodl-tmp/arl/data/spider_clean
  ```
- **用 arl_fw 的 `eval_sql.py` 评 test，只需改 `--data` 一个参数**：
  `--data /root/autodl-tmp/arl/data/spider_clean/test.jsonl`（只评非空子集就用 `test_nonempty.jsonl`），不需要 `--db-root`，因为 `resolve_db_path` 会直接用 metadata 里的 db_path。
  - 如果非要用 `--db-root`，必须指向 `.../spider/test_database`。注意 eval_sql 文档里的示例路径（`data/spider_dev.jsonl`、`data/spider/database`）是旧的；新的 dev 路径是 `spider_clean/dev.jsonl`。
- 用途：dev 用来挑检查点，test 只做最终的一次性评估（D5）。

## 9. 裁定 D6、D7 后的最终清洗口径（2026-11-26）
- **D6**：训练完全不用 train_others（6 个库全是空表），清洗时加 `--no-train-others`。
- **D7**：验证集候选库新增一条确定性规则——标准结果为空的比例超过 `--val-max-empty-frac`（默认 0.3）的库，不进验证集候选，留在训练池里。
  - 被排除的库及其空结果比例写在 `clean_report.json` 的 `5_split.excluded_from_val_by_empty_frac`；验证集各库的空结果比例写在 `val_db_empty_frac`。
  - 种子和分档取库的逻辑都不变。
- **最终命令**：
  ```
  python3 /root/autodl-tmp/arl/datakit/prep_spider.py \
      --spider-dir /root/autodl-tmp/arl/data/spider_raw/omnisql/data/spider \
      --out-dir /root/autodl-tmp/arl/data/spider_clean --no-train-others
  ```
- **各文件用途**：
  - RL 训练：`train_nonempty.jsonl`；
  - 挑检查点：`val_nonempty.jsonl`；
  - 报告：dev 和 test 都同时给全量与非空两个口径；
  - test 只做最终的一次性评估。
- 当前结果的条数见 `onmachine/DATA_FACTS.md` 的「Spider cleaning v2」。
