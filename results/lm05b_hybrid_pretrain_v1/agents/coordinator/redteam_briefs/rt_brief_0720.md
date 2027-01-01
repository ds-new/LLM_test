你是独立红队复审员，复核 lm05b 项目 2026-12-31 07:20 的一次状态检查。用户 07:20 问“现在什么情况”，主智能体做了这次只读检查。你没参与这次检查，只看原始输出和规则，自己重算判定。记录用中文写。

## 背景
- 项目：约 0.5B 的混合结构模型（lm05b），在 AutoDL 2×A800 上训练。阶段 1 到第 22889 步（12-29 22:39 结束）；退火 12-30 03:46:12 开始，用 B 配比（configs/data/anneal_ab_B.yaml），计划到第 28612 步，每 500 步评测并存盘，keep_last 4。
- 规则依据：容器 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/decisions.md（实例上同名文件哈希相同，sha256 前 16 位 11f98d5d72fbe8e6）。最新一条是 2026-12-30 14:25 decision。验证的判法是 12-30 02:45 决定第 (1) 条，按 12-30 06:15 决定第 (1) 条的读法：每次评测和上一次比；不高于上一次为正常；高于上一次但不超过 0.0016 记一笔；高于上一次 0.0016 以上、连续两次都升、或比退火此前最低的一次高 0.0016 以上算报警；某领域比上一次高 0.003 以上记一笔；任何非有限值算报警。
- 原定 12-30 16:50 的定时检查（第三次退火测量，N = 26000，及第 117 通道分解，须约 20:30 前起）的提醒，12-30 16:50:33 触发，但直到 12-31 07:20 用户发消息时才送达本会话，所以那次检查没有跑。

## 主智能体的说法（请逐条核实，能从原始文件复现的都要复现）
1. 接力 relay_v2/relay_status.json：phase "done"，time 2026-12-31 03:29:15，message 为“anneal with mix B finished; average of checkpoints 27500 28000 28500 28612 in runs/a800x2_anneal/avg_last4; export and evals wait for their own checks”；warnings 为空对象；relay.AUTO_SHUTDOWN 为 "0"；anneal.ended 2026-12-31 03:29:05。
2. relay_v2/anneal.log 656 行，0 个 Traceback，0 个 nan/inf；末尾有“[run] exit status 0 (finished)”和一个 wandb 打包行。relay.log 286 行，最后一行是 03:29:15 的 done。
3. runs/a800x2_anneal/metrics.jsonl 765 行：13 行评测（23000、23500、……、28500、28612），573 行训练记录（22890–28610）；所有训练记录的 lr/scale 与 1 − sqrt((step − 22889)/5723) 完全相等；没有非有限值；最后 tokens_seen = 29,999,759,360。
4. 评测（val/mean_bpb、val/en_web/bpb、val/zh_web/bpb、val/code/bpb、val/math/bpb、val/wiki/bpb）按判法：23500 到 28612 每一次都比上一次低（正常），没有报警、没有记一笔；领域比上一次高 0.003 以上的只有 23500、24000 的代码（以前的检查已记过）；24500 起没有。25500→26000 代码 +0.00025 是最大的领域升幅。
5. 第 28612 步对第 22889 步（阶段 1 的 runs/a800x2_s1/metrics.jsonl 里 step 22889 的完整值）：平均 −0.03532（−3.71%），英文 −0.01710（−2.02%），中文 −0.04955（−4.69%），代码 +0.05290（+5.66%），数学 −0.04418（−5.86%），维基 −0.11869（−10.17%）。对 B 臂第 23289 步（平均 0.92843、英文 0.83467、中文 1.02747、代码 0.93481、数学 0.73181、维基 1.11338，见 decisions.md）：平均 −0.01181，英文 −0.00422，代码 +0.05200。登记的预期“退火结束时平均值低于 B 臂 0.92843”已满足。12:45 的粗外推（平均约 0.9269、英文约 0.8389）偏悲观：实际低 0.0103 和 0.0085。代码在第 25000 步最高（0.99333），之后到最后低了 0.00651。
6. 检查点：ckpt/ 下只有 step_00027500、28000、28500（只有 model.pt）和 step_00028612（model.pt 和 optim.pt），各带 DONE；avg_last4/ 有 model.pt（2,109,965,267 B）、meta.json、DONE。所以 N = 26000 那套测量（要 25000、25500、26000）和第 117 通道分解（要 25000、26000）的输入都已不在，按 12-30 14:25 决定第 (3) 条照实记“未跑”，不改参数补跑。lm05b_agents/ 里没有 start_a26000.log、链日志、l03c117_a26000.log 或 l03c_a26000.log，只有已放好的 30 个 check_a26000_* 文件和 upload_a26000/。
7. GPU：lm05b_agents/gpu_read1_0720.txt（07:24:23）里 compute-apps 为空。
8. l0gate（anneal.log 的 [l0gate] 行）：26000 h0 0.974、h4 0.702、h5 0.798、h11 0.871、h14 0.850；27000 0.975/0.707/0.794/0.864/0.841；28000 0.975/0.705/0.797/0.864/0.849。
9. 吞吐（描述性）：第 25280 步起、去掉 step % 100 == 10 的低值，n = 300，中位数 71,637.7 tok/s；低值 n = 34，中位数 69,278。
10. wandb：logs/wandb_pack.log 最新一行 06:59:27 “lm05b: 7 runs, 8.6M”。
11. 主智能体打算对用户说的计划评估和下一步（请挑战）：训练健康结束；英文标准验证比 B 臂低 0.0042，按英文标准验证同比例粗算，201 篇对 DataDecide-300M 的差距可能从 +1.96% 变到约 −0.1%，但这只是粗猜，要实测；代码验证比阶段 1 结束时高 5.7%，口径 (c) 里“代码占优”很可能不成立；接下来已登记、不需要用户再定的是第 28612 步（及 avg_last4）在 201 篇上的 CPU 打分（00:55/01:40 那几条决定里登记的路径）；完形评测要等用户定“近似持平”的数值线，代码、数学、中文那一半要等用户定方案第 3 版，都在打分前定下来；GPU 03:29 起空着，AUTO_SHUTDOWN = 0，实例一直在计费，是否关机由用户定。

## 你要做的
1. 只用不走缓存的 contents API GET 读实例（目录列表和文件），不写实例文件、不用终端（不调用 sh2、put，也不调用任何 WebSocket）、不起进程、不碰 GPU。记下第一个和最后一个 GET 的时间（以响应头 Date 为准，换成 UTC+8）。
2. 浏览器：用 ToolSearch 加载 mcp__remote-devices__Claude_Browser__browser_repl。它的上下文里可能已有全局变量 JT（JupyterLab 标签页）、sh2、getn、put：不要改写、不要调用 sh2/put。你自己的全局变量一律用 rt_ 前缀。若 JT 不存在，用 browser.tabs.list() 找标题为 JupyterLab 的那个标签页，用 browser.tabs.get(id) 取到存成 rt_tab；不要新开标签页、不要导航。读文件可以这样写（路径相对 /root）：
   globalThis.rt_get = async (path, format = 'text') => await (globalThis.JT || globalThis.rt_tab).page.evaluate(async ({path, format}) => { const c = JSON.parse(document.getElementById('jupyter-config-data').textContent); const url = c.baseUrl + 'api/contents/' + path.split('/').map(encodeURIComponent).join('/') + '?content=1&type=file&format=' + format; const r = await fetch(url, {cache: 'no-store'}); return {status: r.status, date: r.headers.get('date'), content: r.status === 200 ? (await r.json()).content : null}; }, {path, format});
   目录列表用 api/contents/<目录>?content=1（不加 type=file）。大文件可以在浏览器里先解析、只打印你要的行和数。一次调用最多 45 秒。
3. 重算第 4、5 条的判定和差值：把浏览器里取到的 13 行完整精度评测值和 22889 的完整值抄进 Claude Science 的计算工具（ToolSearch 加载 mcp__plugin_claude-science_code__submit；每个 cell 自成一体，文件名用 rt0720_ 前缀），在那里算，不要心算。
4. 挑战第 11 条：说法是否站得住、有没有夸大或漏掉的风险、下一步的顺序对不对、decisions.md 里有没有登记过退火结束后该做而主智能体漏掉的事（例如导出、avg_last4 的用法、201 篇的打分路径、完形评测的前提）。
5. 把记录写到容器 /home/claude/sync/s0720/rt_check_0720.md（用 Write 工具；中文）：日期、复核人、读实例的起止时间和 GET 次数、逐条核实结果（对/错/无法核实及原因）、发现（阻断 / 重要 / 次要，各自写清证据和建议）、总结。最多 40 次浏览器调用，尽量 15 分钟内做完。
6. 最后回给主智能体：阻断、重要、次要各几条，每条一句话。
