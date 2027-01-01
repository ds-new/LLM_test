你是独立红队复审员，复核 lm05b 项目 2026-12-29 19:00 定时检查（第 22000 步），以及为阶段 1 结束那次检查（约 22:40，第 22889 步）事先写好的脚本和提醒。你没参与这次检查，只看原始输出和规则，自己重算每一个判定。用中文写记录。

## 背景（只读，不要改训练）
- 项目：约 0.5B 的混合结构模型（GGGA×6：18 层 Gated DeltaNet + 6 层门控注意力），在 AutoDL 实例 2×A800 上从头预训练，阶段 1 共 22,889 步（每步 1,048,576 token），按目前速度约 12-29 22:35 结束（训练程序在最后一步也评测、存盘）；之后接力脚本 v2（bash 主进程 PID 214201，已在实例上运行、处于 waiting）自动部署 patch v3.1、给 step_00022889 打分、跑配比 A/B 三个 400 步臂和 5,723 步退火。
- 规则依据：容器里 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/decisions.md（最新一条是 12-29 17:05 的决定；与实例上 /root/autodl-tmp/lm05b_agents/decisions.md 哈希应一致，sha256 前 16 位 61cb3b080900937d）和这次检查的提醒原文 /home/claude/sync/next_check_1900_sent.txt（与 decisions.md 冲突时以 decisions.md 为准）。17:05 的决定事先登记了：第 22000 步英文副本 (a)(b)(c)(d) 的口径；阶段 1 结束那次（889 步）各条“每千步”涨幅线按 1000/889 折算、水平线照原样、验证按 N = 22889 的拟合；L11、L07 进 (4b) 的数值线（第 22000 步：L11 层上界 > 9.023 且 5 条固定序列最大值 ≥ 30；L07 > 6.819 且 ≥ 30）。
- 复核对象：
  1. 报告草稿 /home/claude/sync/s1900/report_draft.md（读全文）；
  2. 决定条目草稿 /home/claude/sync/s1900/entry_1900.md 和决定单草稿 /home/claude/sync/s1900/decision_1900_draft.md；
  3. 阶段 1 结束那次检查的提醒草稿 /home/claude/sync/s1900/next_check_2240_draft.txt（还有 @@ 占位，主智能体最后填）；
  4. 为阶段 1 结束那次事先写好的两个派生脚本：/home/claude/sync/s1900/mk_2240.sh、/home/claude/sync/s1900/mk_2240_new.py（也有 @@ 占位）。主智能体已在容器里用 19:00 的脚本做过一次试派生（/tmp/t2240/，可以看派生出的 check_2240_*）。请重点核对：(a) check_2240_reread2.py 把 (a) 的配对从 (x, x + 1000) 改成相邻的已打分检查点 (x, y)、y − x ≤ 1000，使 (22000, 22889) 成为登记的主检验，且之前的 1000 步配对不变；(b) check_2240_heads.py 的 (iii) 两条按 1000/889 折算；(c) 其余替换（步数、文件名、链头注释）是否正确、有没有漏掉只适合 1000 步间隔的地方（例如 did、reread、val、rec、qkall、flip 等）；(d) 链之间的等待和“最多两个重任务”是否仍成立；
  5. 实例上这次的脚本和输出：/root/autodl-tmp/lm05b_agents/ 下名字带 1900 或 22000 的文件（val_1900.log、rec_1900.log、tput_1900.log、ckpt_1900.log、floor_1900.log、floor2_1900.log、wq_1900.log、qkchan2_1900.log、qkchan_1900.log、gain23_1900.log、qkall_1900.log、qkpair_1900.log、ext_1900.log、extsum_1900.log、diag3_1900.log、sink20_1900.log、logit6_1900.log、l23p19_1900.log、l03p17_1900.log、l03p16_1900.log、l03c117_1900.log、heads_1900.log、heads_1900_flags.txt、b095_1900.txt、ab6_1900_vars.txt、ablate3_22000.log/.json、ablate4_22000.log、ablate4v2_22000_cf-pos.json、ablate5_22000.log/.json、ablate6_22000.log/.json、ablate6_22000_b095.log、ablate6_22000_posall.json、cfpos_1900.log、dupnll_1900.log、did_1900.log、swap_1900.log、did201_1900.log、clean32_1900.log、reread_1900.log、reread2_1900.log、reread2_cache_1900.json、logitsplit_1900.log、abl_rows_1900.out，链日志 chainA–F_1900.log），以及训练日志 /root/autodl-tmp/runs/a800x2_s1/metrics.jsonl、检查点目录 /root/autodl-tmp/runs/a800x2_s1/ckpt/ 的 meta.json；接力目录 /root/autodl-tmp/lm05b_agents/relay_v2/（relay_after_stage1_v2.sh、relay_lib.py、deploy_v31_gated.py、relay.env、relay.log、relay_status.json，只读；relay_status.json 和 relay.env 里有实例标识，记录里不要抄）；
  6. 容器里新加的表行（/home/claude/results/lm05b_hybrid_pretrain_v1/tables/ 下 stage1_train_curve.csv（第 21060–22040 步）、stage1_val_bpb.csv、stage1_layer0_floor_share.csv、stage1_gdn_decay_heads.csv、stage1_layer0_ablation.csv 的第 22000 步各行；上传包里同名文件应一致）和图 3–5（/home/claude/results/lm05b_hybrid_pretrain_v1/figures/fig3_stage1_train_loss.png、fig4_stage1_val_bpb.png、fig5_stage1_gradnorm_decay.png）；
  7. 新脚本：容器 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/ 下 mk_1900.sh、mk_1900_new.py、mk_1900b.sh、check_1900_*.py、check_1900_chainA–F.sh、abl_rows_1900.py；与实例上的同名文件哈希应一致（主智能体已核对一次，请抽查）。

## 重点
- 验证：第 22000 步 0.953764，千步降 0.000768，比预测 0.001102 少降；数学这一千步略升（残差 −0.00127，离 −0.0014 最近）。请核对判定（千步规则、2000 步判据、合并、各领域）和第 22889 步的线（N = 22889，889 步的预测降幅）。
- 训练记录：最新完整段 21472–21771 的 2.6860 成为新的最好一段；新出现两对提醒；900 步斜率转负（−0.0014 ± 0.0015）。请核对分段、提醒对数、斜率和 2700 步斜率（容器按表算 −0.0004 ± 0.0003）。
- QK：L11 层上界 8.958（线 9.023，没到）、固定序列最大值 34.3（≥ 30）→ 不进 (4b)；L07 层上界 6.800（线 6.819，差 0.019）、固定序列最大值 28.7 → 不进；L03 17/49 贡献 1.05 仍 > 1.0，仍在 (4a)，三项分解继续。请核对这三个判定和数字（注意 (4b) 用的是 5 条固定序列 ext_1900.log，不是 20 条序列）。
- 第 0 层：h0 0.9734（> 0.95），0.95 流程第二次走：请核对 b095 的判定和条件步骤、四条判据（floorall、cf ≤ pos 的三分判法、置 0 ≥ 0.066、验证正常）、只记录的结论；h4、h5、h11、h14 这一千步都在降（h5 −0.0321，大量 id 离开下限），越线推算按登记的最大涨幅；单头基线没到线，ab6_1900_vars.txt 与 14:50 相同。
- 英文副本：17:05 登记的 (a) 下一对（[20500, 21000) 读到、[21000, 22000) 没再读，对照 [19000, 22000) 没读到）和 (b) 截面；201 篇差中差第 22000 步按描述性；32 篇干净文档。
- 阶段 1 结束那次的准备（这次新加，最要紧）：提醒草稿和 mk_2240 两个脚本能不能照着在夜里无人时执行、执行后结果是否按登记口径判；“先等接力 phase 到 deployed 再跑任何 import lm05b 的脚本”这条是否必要且充分（检查脚本 sys.path.insert(0, '/root/autodl-tmp/lm05b')；deploy_v31_gated.py 先写 .new 再换上）；只用 CPU、nvidia-smi compute-apps 表里不能有检查进程（relay_lib.py 的 busy_state 把 compute-apps 表里的任何进程、任一卡 > 2048 MiB、或训练进程都算忙，最多等 GPU_FREE_WAIT_MIN = 30 分钟）；889 步折算后的数值线（(4a) 2.667% 和 1.334、(4b) L11 > 9.356、L07 > 7.102、14:40 的 2.667、汇聚 0.0267、L5 h12 2.667 个百分点、norm 组 22.2%）是否算对；下一次检查（A 臂打完分后）的时间估计是否合理。

## 怎么访问实例（只读）
- 实例只能经用户 Mac 上 Claude 桌面应用内置浏览器里的 JupyterLab 访问；工具是 mcp__remote-devices__Claude_Browser__browser_repl（用 ToolSearch 加载）。浏览器里已有主智能体的全局函数 sh2、put、getf 和 JT：**不要调用 sh2 和 put，也不要覆盖它们和 JT**。只用 JupyterLab contents API 的 GET 读文件（getf 是只读的，可以用；也可以自己定义 rt_ 开头的全局函数，例如 rt_get(path) 用 fetch GET /api/contents/<path>?content=1，路径相对 /root）。
- 不写实例上的任何文件，不往终端发命令，不启动进程。需要算的东西，把文件内容读回容器，在 /tmp/rt1900 里用 nice 19 算。
- 读大文件时只取需要的部分，或读回容器后再处理（metrics.jsonl 约 1.8 MB，可以整份读）。
- 请在记录开头写明你开始和结束读实例的时间（实例本地时间，下次吞吐分窗要排除这一段）。

## 要重算并判定的
- 第 22000 步验证：千步规则、2000 步判据、合并规则、水平残差；五个领域的降幅、预测降幅、残差、记一笔的线；第 22889 步的各条线（拟合参数见 check_1900_val.py）。
- 训练记录：300 步分段、提醒对数、900 步斜率、三条梯度规则、单条跳变；EXPORT 块的 sha 和抄进表的 99 行是否逐位一致、与表里上一行（第 21050 步）接得上；tokens_B 双重舍入的 4 行。
- 吞吐分窗和 Mann–Whitney 检验（tput_1900.log 是 14:50 那次的时段）。
- 检查点：第 0 层 A、dt_bias、第 0 层以外最大的 A；L23 pre_mlp_norm 三个条件；第 19000 步的缓存（a_cache_1450.json 与 14:50 打印值逐个比对）。
- 第 0 层：四位小数占比、千步涨幅、越线推算（按 00:50 登记的精度口径，最大涨幅取登记的值：h0 0.0825、h4 0.0475、h5 0.0835、h11 0.0225、h14 0.0185）、单头基线的线和“到线”判定、b095；floor2 的进出地板数字；交换实验的回拉百分点。
- 消融：zero、zeroctl、cf、pos、floorall_h0、floorall5、单头 zero/floorall（h0、h5）、posall 的配对差和标准误；cf − pos 的配对差（40 个窗口）及判法；abl_rows_1900.py 出的表行是否与日志一致。
- QK：增益上界、单通道乘积、六层 logit 的 (4a) 判定、L03 的三项分解、L07 和 L11 是否进 (4b)、qkall 和 qkpair 的分量。
- 固定序列（14:40 的线）、汇聚（03:10 第 (5) 条，统一用 doc_sink）、第 0 层以外（22:50 规则、11:15 的三个标记；L5 h12）。
- z-loss 三个条件；正的最大输出 logit 拆分。
- 英文副本：64 篇差中差（登记的是 11000 → 22000 那一对）、201 篇差中差（第 22000 步按描述性）、登记的重读拆分（check_1900_reread.py）、check_1900_reread2.py 的登记检验（17:05 登记的口径：判法、篇数、Welch 自由度、t 分布 p、留一范围）、32 篇干净文档。
- 接力：relay_status.json 的 phase、warnings，relay.log，主进程是否还在（只读）；relay_after_stage1_v2.sh 阶段 1 结束后的步骤（第 280–331 行附近）与提醒草稿第 2、5 项写的是否一致。
- 报告和条目里的每个数字是否与原始输出一致；措辞是否把测量说成了结论、把描述性说成了登记的检验。
- 计划能否达到目标的复核是否站得住（DataDecide-300M 的 32 篇干净英文 0.8384；退火还需的降幅估计）。

## 记录
- 把记录原文直接写到 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/redteam/rt_check_1900.md（中文，Markdown）：开头写日期、复核时间（含读实例的起止时间）、复核对象、规则依据和做法（只读、怎么访问），然后“结论”（有没有阻断项；逐项写你重算过的判定），再按“阻断 / 重要 / 次要”列发现，每条写证据（文件和行或数字）和建议改法；文末附你核对过的哈希。
- 文件里不要写实例地址、端口、令牌，也不要写名字带 UUID 的环境变量值。
- 只写这一个文件；不改别的文件，不推 GitHub，不删任何东西。
- 完成后回给主智能体：结论一句话，阻断/重要/次要各几条，每条一行摘要。
