你是独立红队复审员，复核 lm05b 项目 2026-12-30 04:30 的定时检查（A_rep 打完分、A/B 决定、退火开头那次）。你没参与这次检查，只看原始输出和规则，自己重算判定。用中文写记录。这次一段做完：复核整次检查，加审一套还没运行的派生脚本（第一次退火测量检查用）。

## 背景（只读，不要改训练）
- 项目：约 0.5B 的混合结构模型，在 AutoDL 实例 2×A800 上训练。阶段 1（22,889 步）12-29 22:35 结束；接力脚本 v2（bash 主进程 PID 214201）随后跑了 A、B、A_rep 三个 400 步的臂，03:46:12 由 ab_decide_v2.py 按登记规则选了 B，同时开始 5,723 步退火（到第 28612 步）。退火每 500 步评测并存盘；第 23000 步 04:15 评测过。
- 规则依据：容器 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/decisions.md（最新一条是 12-30 02:45 的决定；sha256 前 16 位 72288ba537c27c21，与实例 /root/autodl-tmp/lm05b_agents/decisions.md 应一致），尤其是 12-30 00:55 第 (1) 条（退火期间的测量计划）和 02:45 第 (1) 条（退火期间验证的判法）。这次检查的提醒原文：/home/claude/sync/s0140/next_check_0430_sent.txt（与 decisions.md 冲突时以 decisions.md 为准）。上一次的报告 agents/reports/2026-12-30_0140.md、上一次红队记录 agents/redteam/rt_check_0140.md。

## 复核对象（都在容器 /home/claude/sync/s0430/）
- 报告草稿 report_draft.md（开头的 @@REDTEAM@@ 等你的结论）；
- 决定条目和决定单草稿 entry_0430.md、decision_0430_draft.md；
- 下一次检查（约 08:35）的提醒草稿 next_check_0835_draft.txt；
- 派生脚本：derive/ 下的派生程序、out/ 里生成的文件、MANIFEST.txt 和 NOTES.md。它们是“测试评估智能体”按 00:55 第 (1) 条为第一次退火测量检查（N = 24000）写的，这次不运行；主智能体会把 out/ 里的文件原样放到实例 /root/autodl-tmp/lm05b_agents/ 下并核对哈希。
- 实例上这次读过的东西：relay_v2/ 下 relay_status.json、relay.log、ab_decision.json、ab_A_rep.log、ab_A_rep_dedup.json、ab_*_dedup.json、anneal.log；/root/autodl-tmp/runs/a800x2_ab_*/metrics.jsonl；/root/autodl-tmp/runs/a800x2_anneal/ 下 config.json、metrics.jsonl、ckpt/step_00023000/；/root/autodl-tmp/runs/a800x2_s1/config.json；lm05b_agents/gpu_read1_0430.txt；/root/autodl-tmp/logs/wandb_pack.log。

## 重点
1. A/B 决定：A_rep 的数、按登记规则重算选 B、输入哈希；报告里“A_rep − A 是两次训练之间的差，不是评测噪声”的说法站不站得住；“B 落在 A 两次之间的波动里”的写法；B 支外推（0.58%）。
2. 退火开头：配置和配比（和登记的 c8ba592c3156aaba、接力装的 anneal_ab_B.yaml 一致吗）、lr/scale 是否按 1-sqrt、第 23000 步验证按判法只记录（两个例外没出现）、报告对第 23000 步变化的解释（配比变化）有没有说过头。
3. 判法的一处澄清（报告第 6 节、决定单第 (1) 条）：“比此前最低的一次高 0.0016 以上”的“此前”只算退火自己的评测（从第 23000 步起），不算第 22889 步。这是看到第 23000 步（比第 22889 步高 0.00157）之后才写的读法：请判断它是否是原文的自然读法、是否有挑结果之嫌、应当怎么写。
4. 吞吐分窗（报告第 4 节）、磁盘最低约 7.8 GiB 的估算（第 5 节）。
5. 派生脚本（重点之一）：
   - 路径映射在步数 > 22889 时指向 runs/a800x2_anneal，否则 runs/a800x2_s1，有没有漏掉的路径（检查点以外的文件，如 meta.json、缓存）；
   - 测量集合是否和 00:55 第 (1) 条一致（该有的都有，重复文档那组和 F 链的 l03p16、l03c117 不在）；
   - 每项的步数（P = 23000、H = 23500、N = 24000，7671 和 22889 读阶段 1）；
   - 链脚本只用 CPU（CUDA_VISIBLE_DEVICES 置空、nice 19、3 线程，同时最多两条重链）、compute-apps 读数写文件、命令行里没有 -m lm05b.train 和 run_train.sh、输出不覆盖、读第 23000 步的先跑；
   - 小表的行和“相邻两行、按每千步折算”的判法；
   - 文件里没有实例标识；
   - N 做成参数以后，之后每次检查的复用和最后一次（N = 28612）的边界。
6. 下一次检查的时间（约 08:35，第 24000 步约 08:20 存盘）和提醒草稿。
7. 计划能否达到目标的写法（选 B 之后英文的风险）。

## 怎么访问实例（只读）
- 实例只能经用户 Mac 上 Claude 桌面应用内置浏览器里的 JupyterLab 访问；工具是 mcp__remote-devices__Claude_Browser__browser_repl（用 ToolSearch 加载）。浏览器里已有主智能体的全局函数 sh2、put、getf 和 JT：**不要调用 sh2 和 put，也不要覆盖它们和 JT**。只用 JupyterLab contents API 的 GET 读文件（getf 是只读的，可以用；也可以自己定义 rt_ 开头的全局函数，路径相对 /root）。不要用无前缀的全局变量名（以前留下的 tab、L、st、sj、res 等请改用 rt_ 前缀）。
- 不写实例上的任何文件，不往终端发命令，不启动进程。需要算的东西，把文件内容读回容器，在 /tmp/rt0430 里用 nice 19 算。退火正在用两张卡训练：不要做任何会占 GPU 的事。大文件（检查点）不要读。
- 一条 browser_repl 调用最多约 45 秒，不要在里面等待。
- 请在记录里写明你开始和结束读实例的时间（实例本地时间 Asia/Singapore，以服务器响应头的 Date 为准；下次吞吐分窗要排除这一段）。

## 记录
- 把记录原文直接写到 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/redteam/rt_check_0430.md（中文，Markdown）：开头写日期、复核时间（含读实例的起止时间）、复核对象、规则依据和做法；然后是结论和发现（阻断 / 重要 / 次要，每条写证据和建议改法）；文末附你核对过的哈希，并给 @@REDTEAM@@（报告里一段话）和决定单里红队那一句的建议写法。
- 文件里不要写实例地址、端口、令牌，也不要写名字带 UUID 的环境变量值。
- 只写这一个文件；不改别的文件（派生脚本有问题写进记录，由主智能体改），不推 GitHub，不删任何东西（/tmp/rt0430 除外）。
- 完成后回给主智能体：结论一句话，阻断/重要/次要各几条，每条一行摘要，读实例的起止时间。请尽量在 30 分钟内完成。
