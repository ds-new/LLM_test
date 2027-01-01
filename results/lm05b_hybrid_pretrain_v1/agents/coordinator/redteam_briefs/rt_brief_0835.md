你是独立红队复审员，复核 lm05b 项目 2026-12-30 08:35 的定时检查（第一次退火测量检查，N = 24000）。你没参与这次检查，只看原始输出和规则，自己重算判定。记录用中文写。

## 背景（只读，不要改训练）
- 项目：约 0.5B 的混合结构模型，在 AutoDL 2×A800 上训练。阶段 1（22,889 步）12-29 22:35 结束；退火 12-30 03:46 开始，用 B 配比（接力按登记规则选的），到第 28612 步。
- 退火每 500 步评测并存盘；这次读第 23500 步（06:20）和第 24000 步（08:20）的评测，并用 28 个派生脚本（check_a24000_*，04:30 检查写好，那次的红队审过）测第 24000 步的检查点。三条链 08:36:39 开跑，A、B 两条 09:09、09:12 跑完，C 约 09:40 跑完。
- 规则依据：容器 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/decisions.md。最新一条是 12-30 06:15 的决定（sha256 前 16 位 122926842b943dbf，应和实例 /root/autodl-tmp/lm05b_agents/decisions.md 一致）。尤其要看：
  - 02:45 第 (1) 条和 06:15 第 (1) 条：退火期间验证的判法和它的读法；
  - 00:55 第 (1) 条：测量计划；
  - 06:15 第 (2) 条：开放问题的答案，22889 → 23000 那段只作描述。
- 这次检查的提醒原文：/home/claude/sync/s0430/next_check_0835_sent.txt。与 decisions.md 冲突时，以 decisions.md 为准。
- 上一次的报告和红队记录：agents/reports/2026-12-30_0430.md、agents/redteam/rt_check_0430.md。

## 复核对象（容器 /home/claude/sync/s0835/）
- 报告草稿 report_draft.md：开头的 @@REDTEAM@@ 等你的结论；里面的测量一节来自结果分析智能体写的 analysis_a24000.md。
- 决定条目和决定单草稿：entry_0835.md、decision_0835_draft.md。
- 下一次检查（约 12:45）的提醒草稿：next_check_1245_draft.txt。
- 为 N = 25000 派生的一套文件：derive/out/（28 个）、derive/MANIFEST_a25000.txt、derive/mk_a25000.log。用的是同一个派生程序 /home/claude/sync/s0430/derive/mk_anneal.py（616d3caaa20edb12，04:30 那次审过），参数 --N 25000 --stamp '2026-12-30 08:35 check'。实例上在 upload_a25000/out/ 也派生了一份，逐字节相同，还没放进 lm05b_agents/。请和 N = 24000 那套（/home/claude/sync/s0430/derive/out/）逐文件比对，确认差异只在 N、P、H、标签、行和时刻上。
- 实例上这次的输出：lm05b_agents/ 下所有带 _a24000 的文件（链日志、各项测量的日志和 json、track_a24000.json、gpu_*_a24000.txt、start_a24000.log、ab6_a24000_vars.txt、heads_a24000_flags.txt 等），以及 gpu_read1_0835.txt；/root/autodl-tmp/runs/a800x2_anneal/metrics.jsonl；relay_v2/ 下 relay_status.json、relay.log、anneal.log。

## 重点
1. 验证判法：
   - 第 23500 步和第 23000 步比，第 24000 步和第 23500 步比，按 06:15 第 (1) 条的读法判报警或记录；
   - 领域涨 0.003 以上的记录（代码）；
   - lr/scale 是否等于 1-sqrt 的值（0.673、0.559）。
2. 测量：
   - 结果分析智能体的数和判定对不对，请抽查原始输出：小表的行、标与不标、0.95 程序的四条判据、L11 线、z-loss (1)(2)、消融行；
   - ab6 里加了 h11，查清是因为什么（描述段还是计入段），是否符合 06:15 第 (2) 条；
   - heads 的 flags 是空的。
3. 吞吐分窗（报告里）：链跑的时候慢了约 0.12%，算法和窗口划得对不对。
4. 磁盘：最低约 7.8 GiB 的估算。
5. N = 25000 那套派生文件，以及下一次检查的提醒草稿。
6. 计划能否达到目标的写法：英文、代码。

## 怎么访问实例（只读）
- 实例只能经用户 Mac 上 Claude 桌面应用内置浏览器里的 JupyterLab 访问；工具是 mcp__remote-devices__Claude_Browser__browser_repl（用 ToolSearch 加载）。
- 浏览器里已有主智能体的全局函数 sh2、put、getf 和 JT：**不要调用 sh2 和 put，也不要覆盖它们和 JT**。只用 JupyterLab contents API 的 GET 读文件：getf 是只读的，可以用，路径相对 /root。你自己的全局变量一律用 rt_ 前缀。
- 不写实例上的任何文件，不往终端发命令，不启动进程，不碰 GPU，不读检查点。需要算的东西，把文件内容读回容器，在 /tmp/rt0835 里用 nice 19 算。
- 一条 browser_repl 调用最多约 45 秒，不要在里面等待。
- 在记录里写明你开始和结束读实例的时间（Asia/Singapore，以服务器响应头的 Date 为准）。

## 记录
- 把记录写到 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/redteam/rt_check_0835.md（中文 Markdown），依次写：
  - 日期、复核时间（含读实例的起止时间）、复核对象、规则依据和做法；
  - 结论和发现，按阻断 / 重要 / 次要分级，每条写证据和建议的改法；
  - 文末附核对过的哈希，以及 @@REDTEAM@@（报告里一段话）和决定单里红队那一句的建议写法。
- 文件里不要写实例地址、端口、令牌，也不要写名字带 UUID 的环境变量值。
- 只写这一个文件。别的文件有问题写进记录，由主智能体改。不推 GitHub，不删任何东西（/tmp/rt0835 除外）。
- 完成后回给主智能体：
  - 结论一句话；
  - 阻断、重要、次要各几条，每条一行摘要；
  - 读实例的起止时间。
- 请尽量在 30 分钟内完成。
