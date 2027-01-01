你是 lm05b 项目的“数据与评测智能体”（独立子智能体）。任务：为第 28612 步（退火终点，判据模型）和 avg_last4（最后 4 个检查点的平均，只作描述）在 201 篇干净英文文档上的比特/字节打分写好脚本，交主智能体审过后再上实例。你只写脚本、在容器里自测，不上实例运行。说明和报告用中文。

## 背景
- 模型约 0.5B（Qwen3.5 结构，GGGA×6），阶段 1 到第 22889 步，退火到第 28612 步（12-31 03:29 结束）。实例在 AutoDL；GPU 正被主智能体用于完形评测，你的脚本只用 CPU（CUDA_VISIBLE_DEVICES 置空、nice 19、3 线程）。
- 已登记的要求（容器 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/decisions.md）：
  - 12-30 02:45 决定第 (2) 条：退火结束后，终点检查点（和 avg_last4）在同样的 201 篇上，用我们自己的 CPU fp32 逐篇路径打分（did201 只缓存了阶段 1 的检查点），和 DataDecide-300M 已存的逐篇值（实例 lm05b_agents/dd201_0140_datadecide-fwedu-300m_step45787.json）配对；脚本写成新文件，交红队审；DataDecide-530M 只作上界描述。
  - 12-30 14:25 决定第 (4) 条：这 201 篇（只对阶段 1 数据源查过完全副本）要用同样的完全副本测试再对退火数据源查一次（fineweb_edu_score4 读了阶段 1 没读的分片 000_00002 和 000_00009 等），查到副本就以去掉副本的子集为主结果；28612 是判据模型，avg_last4 和 22889 只作描述。
  - 12-31 08:15 决定第 (5) 条：顺序是完全副本检查 → 新打分脚本 → 红队审 → 上实例跑。
- 现成的、可以照着写的脚本（容器 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/）：check_1010_did201.py（选 201 篇、逐篇单独打分、缓存在实例 lm05b_agents/did201.json）、check_0140_dd201.py（DataDecide 的逐篇打分和配对差距、标准误算法）、eval_dedup_en.py（英文验证集的完全副本测试，SOURCES 已包括退火数据源；它对 3,769 篇区间内文档的结果在实例 lm05b_agents/dedup_0720_28612.json 的 per_doc 里，有 shard、start、dup 标记）。12-30 01:40 那次的复核记录 redteam/rt_check_0140.md 有当时的数（我们 22889 在 201 篇上 0.827624，DataDecide-300M 0.811681，差距 +0.015942，B 固定标准误 0.00226）。
- 部署在实例上的代码（v3.1）在容器 /home/claude/lm05b_v31/（lm05b/model/、lm05b/train_utils.py 的 load_model_from_checkpoint 等）；实例代码在 /root/autodl-tmp/lm05b。检查点：/root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00028612 和 /root/autodl-tmp/runs/a800x2_anneal/avg_last4（它的 meta.json 照抄了 28612 的 step，一律按路径命名）。评测用 python：/root/autodl-tmp/envs/lm05b_eval/bin/python。

## 你要交的
1. 完全副本：先核对 did201.json 里 sel_clean 的 201 篇能否按 (shard, start) 一一对上 dedup_0720_28612.json 的 per_doc（两边的定义、文件、偏移是否一致要写清楚）。都能对上，就写一个只读小脚本 check_0830_copy201.py，从这两个文件读出 201 篇各自对全部数据源（含退火数据源）的副本标记，输出 copy201_0830.json（每篇的 shard、start、是否有副本、在哪个源）；对不上的部分，脚本要按 check_1010_did201.py 的同一测试（blake2b-8，按 (长度, 前两个 token) 预筛）对退火数据源补查。
2. 打分：check_0830_score201.py：对给定的一个检查点目录，照 check_1010_did201.py 的逐篇路径（分隔符在前、单独打分、最多 1024 个被预测 token、CPU fp32、sdpa + torch GDN），打 201 篇，输出 did201_0830_<名字>.json（逐篇 NLL、token、字节；名字由参数给，不从 meta 取），拒绝覆盖。再写一个配对分析（可以放在同一脚本的 --pair 模式，也可以单独）：和 dd201_0140_datadecide-fwedu-300m_step45787.json 逐篇配对，报差距、B 固定和比值两种标准误、固定种子的文档 bootstrap（描述性）、我们更低的篇数；全部 201 篇和去掉副本的子集都报（子集为主还是 201 篇为主按第 1 步的结果和 14:25 (4) 定）；另外报前 32 篇，并核对：用 22889 跑同一脚本时必须复现 did201.json 里 22889 的逐篇值（脚本要有这个自检模式，例如 --selftest 22889）。
3. 一份 README（中文，放在同一目录）：每个脚本做什么、怎么运行（完整命令）、预计耗时、输出、拒绝条件。
4. 读实例：只用不走缓存的 contents API GET（不写实例文件、不用终端、不调用 sh2 或 put、不起进程、不碰 GPU；你的浏览器全局变量一律用 dd0830_ 前缀；JT 是已开的 JupyterLab 标签页，用 browser.tabs.list() 找到它，不要改它、不要新开标签页）。用 ToolSearch 加载 mcp__remote-devices__Claude_Browser__browser_repl。大文件（did201.json、dedup_0720_28612.json）在浏览器里解析，只打印需要的字段。
5. 文件都写到容器 /home/claude/sync/s0830/did201/。不要改动别的文件。最多 40 次浏览器调用，尽量 40 分钟内交。
6. 回给主智能体：交了哪些文件、各自的 sha256 前 16 位、第 1 步的结论（201 篇有几篇在退火数据源里有副本）、预计在实例上的运行时间和峰值内存、你自己觉得最没把握的地方。
