你是独立红队复审员，复核 lm05b 项目 2026-12-30 12:45 的定时检查（第二次退火测量检查，N = 25000）。你没参与这次检查，只看原始输出和规则，自己重算判定。记录用中文写。

这次分两段做。**第一段（现在）**看已经定稿的部分；第二段等结果分析智能体整理完测量、主智能体写好报告和决定单草稿后，主智能体会给你发消息，你接着做，记录写在同一个文件里。

## 背景（只读，不要改训练）
- 项目：约 0.5B 的混合结构模型，在 AutoDL 2×A800 上训练。阶段 1（22,889 步）12-29 22:35 结束；退火 12-30 03:46 开始，用 B 配比，到第 28612 步。
- 退火每 500 步评测并存盘；这次读第 24500 步（10:27:37）和第 25000 步（12:31:39）的评测，并用 28 个派生脚本（check_a25000_*，08:35 检查写好、那次的红队审过）测第 25000 步的检查点。三条链 12:46:45 开跑；链跑完后跑一次 L03 的加测 check_a25000_l03x.sh（08:35 写好、审过、11:05 放好）。
- 规则依据：容器 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/decisions.md。最新一条是 12-30 11:10 的决定（sha256 前 16 位 de06fef7e3a9ba0d，应和实例 /root/autodl-tmp/lm05b_agents/decisions.md 一致）。尤其要看：
  - 02:45 第 (1) 条和 06:15 第 (1) 条：退火期间验证的判法和它的读法；11:10 第 (1) 条：0.95 程序第四条从第 24500 步起的读法；
  - 00:55 第 (1) 条：测量计划；04:30 第 (2) 条：22889 → 23000 只作描述；06:15 第 (2) 条；
  - 11:10 第 (2) 条：L03 的加测和第 117 通道的分解；第 (5) 条：口径 (c) 代码那一半要在退火结束前定。
- 这次检查的提醒原文：/home/claude/sync/s0835/next_check_1245_sent.txt。与 decisions.md 冲突时，以 decisions.md 为准。
- 上一次的报告和红队记录：agents/reports/2026-12-30_0835.md、agents/redteam/rt_check_0835.md。

## 第一段的复核对象
1. 验证判法（报告草稿 /home/claude/sync/s1245/report_main.md 第 2 节；摘要里的验证几条）：
   - 第 24500 步和第 24000 步比、第 25000 步和第 24500 步比，按规则判报警或记录；领域高 0.003 以上才记；lr/scale 是否等于 1-sqrt 的值（0.469、0.393）；
   - 差值按完整精度：22889 用阶段 1 /root/autodl-tmp/runs/a800x2_s1/metrics.jsonl 的完整值；学习率积分的算法（按 (a, b] 求和）。
2. 为 N = 26000 派生的一套（容器 /home/claude/sync/s1245/derive/：out/ 28 个、MANIFEST_a26000.txt、expected_a26000.sha16、mk_a26000.log；同一个 mk_anneal.py，参数 --N 26000 --stamp '2026-12-30 12:45 check'）。实例 lm05b_agents/upload_a26000/out/ 也生成了一份（同目录下 MANIFEST_a26000.txt、actual.sha16、mk_a26000.log），还没放进 lm05b_agents/。请和 N = 25000 那套（/home/claude/sync/s0835/derive/out/）逐文件比，确认差异只在 N、P、H、标签、行、时刻，和规则要求的结构差异上；两份逐字节相同。
3. 第 117 通道的分解（新代码）：/home/claude/sync/s1245/l03c/ 下的 mk_l03c117.py 和它生成的 out/check_a26000_l03.py、out/check_a26000_l03c.sh、MANIFEST_l03c.txt。
   - 来源是 agents/check_2155_l03.py（62b179b1e784bc71），路径映射和检查函数取自审过的 mk_anneal.py。
   - 实例 lm05b_agents/upload_a26000/l03c/ 有一份暂存（12:50）。请审：派生是否只改了该改的；包装脚本的守卫、输出名、检查点在约 16:50 那次跑时（25000、26000）是否都在、只用 CPU、一次一项、命令行里没有 -m lm05b.train / run_train.sh；它和 check_a25000_l03x.sh 第 2 版（/home/claude/sync/s0835/l03x_v2/）的差别是否合理。
   - 容器里的试跑：/tmp/l03c_dry/test.sh 和 dry.sh。
4. 口径 (c) 代码那一半的方案草案：/home/claude/sync/s1245/proposal_c_code_1245.md。请审事实（实例上有哪些参照、Pythia 每步的 token 数和 step14000 约 29.4B、我们退火结束时约 30.0B、代码 val 切分的大小）、默认选择是否站得住、有没有漏掉会让结果事后可挑的地方。
5. 实例状态（第 1 节的数还没写进草稿，下面是主智能体 12:46 读到的，请抽查）：
   - relay：phase anneal，warnings 没有键；relay.log 285 行，没有 WARNING、fail、not idle；anneal.log 245 行，0 Traceback、0 非有限值；
   - l0gate 25000：h0 0.974、h4 0.702、h5 0.777、h11 0.864、h14 0.814；
   - 检查点：23500、24000、24500 只有 model.pt，25000 带 optim.pt；数据盘剩 12,824,940,544 字节；
   - compute-apps 12:46:01 只有 290538、290539（gpu_read1_1245.txt）。

## 怎么访问实例（只读）
- 实例只能经用户 Mac 上 Claude 桌面应用内置浏览器里的 JupyterLab 访问；工具是 mcp__remote-devices__Claude_Browser__browser_repl（用 ToolSearch 加载）。
- 浏览器里已有主智能体的全局函数 sh2、put、getf、getn 和 JT：**不要调用 sh2 和 put，也不要覆盖它们和 JT**。只用 JupyterLab contents API 的 GET 读文件：getn(path) 只读、不走缓存，可以用，路径相对 /root；getf 走缓存，不要用。你自己的全局变量一律用 rt_ 前缀。
- 不写实例上的任何文件，不往终端发命令，不启动进程，不碰 GPU，不读检查点。需要算的东西，把文件内容读回容器，在 /tmp/rt1245 里用 nice 19 算。
- 测量链和 L03 加测还在实例上跑：不要读它们正在写的输出（带 _a25000 的测量文件、l03x 的输出），第二段再看。
- 一条 browser_repl 调用最多约 45 秒，不要在里面等待。
- 在记录里写明你每段读实例的起止时间（Asia/Singapore，以服务器响应头的 Date 为准）。

## 记录
- 写到 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/redteam/rt_check_1245.md（中文 Markdown），依次写：
  - 日期、复核时间（含读实例的起止时间）、复核对象、规则依据和做法；
  - 结论和发现，按阻断 / 重要 / 次要分级，每条写证据和建议的改法；
  - 文末附核对过的哈希。第二段完成后再写 @@REDTEAM@@（报告里一段话）和决定单里红队那一句的建议写法。
- 文件里不要写实例地址、端口、令牌，也不要写名字带 UUID 的环境变量值。
- 只写这一个文件。别的文件有问题写进记录，由主智能体改。不推 GitHub，不删任何东西（/tmp/rt1245 除外）。
- 第一段做完后回给主智能体：结论一句话；阻断、重要、次要各几条，每条一行摘要；读实例的起止时间。然后停下，等第二段的消息。
- 第一段请尽量在 25 分钟内完成。
