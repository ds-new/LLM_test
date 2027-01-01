你是独立红队复审员，复核 lm05b 项目 2026-12-29 06:40 定时检查（第 19000 步）。你没参与这次检查，只看原始输出和规则，自己重算每一个判定。用中文写记录。

## 背景（只读，不要改训练）
- 项目：约 0.5B 的混合结构模型（GGGA×6：18 层 Gated DeltaNet + 6 层门控注意力），在 AutoDL 实例 2×A800 上从头预训练，阶段 1 共 22,889 步（每步 1,048,576 token），约 12-29 22:30 结束；之后接力脚本 v2（bash 主进程 PID 214201，已在实例上运行、处于 waiting）自动部署 patch v3.1、跑配比 A/B 和退火。
- 规则依据：容器里 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/decisions.md（最新一条是 12-29 04:20 的决定；与实例上 /root/autodl-tmp/lm05b_agents/decisions.md 哈希应一致，sha256 前 16 位 acf2acd352645765）和这次检查的提醒原文 /home/claude/sync/next_check_0640.txt（与 decisions.md 冲突时以 decisions.md 为准）。
- 复核对象：
  1. 报告草稿 /home/claude/sync/s0640/report_draft.md（读全文）；
  2. 决定条目草稿 /home/claude/sync/s0640/entry_0640.md；
  3. 下次检查（约 10:45，第 20000 步）的提醒草稿 /home/claude/sync/next_check_1045_draft.txt；
  4. 实例上这次的脚本和输出：/root/autodl-tmp/lm05b_agents/ 下名字带 0640 或 19000 的文件（rec_0640.log、val_0640.log、tput_0640.log、acache_0640.log、a_cache_0640.json、meta_cache/step_00017000.meta.json、ckpt_0640.log、floor_0640.log、floor2_0640.log、wq_0640.log、qkchan2_0640.log、qkchan_0640.log、gain23_0640.log、qkall_0640.log、qkpair_0640.log、ext_0640.log、extsum_0640.log、diag3_0640.log、sink20_0640.log、logit6_0640.log、l23p19_0640.log、l03p17_0640.log、l03p16_0640.log、l03c117_0640.log、heads_0640.log、b095_0640.txt、ab6_0640_vars.txt、ablate3_19000.log/.json、ablate4_19000.log、ablate4v2_19000_cf-pos.json、ablate5_19000.log、ablate6_19000.log、cfpos_0640.log、dupnll_0640.log、did_0640.log、swap_0640.log、did201_0640.log、clean32_0640.log、reread_0640.log、reread2_0640_t18.log、reread2_0640.log、reread2_cache_0640.json、logitsplit_0640.log、abl_rows_0640.out，链日志 chainA–F_0640.log），以及训练日志 /root/autodl-tmp/runs/a800x2_s1/metrics.jsonl、检查点目录 /root/autodl-tmp/runs/a800x2_s1/ckpt/ 的 meta.json；
  5. 容器里新加的表行（/home/claude/results/lm05b_hybrid_pretrain_v1/tables/ 下 stage1_train_curve.csv、stage1_val_bpb.csv、stage1_layer0_floor_share.csv、stage1_gdn_decay_heads.csv、stage1_layer0_ablation.csv 的第 19000 步各行；上传包里同名文件应一致）和图 3–5（/home/claude/results/lm05b_hybrid_pretrain_v1/figures/fig3_stage1_train_loss.png、fig4_stage1_val_bpb.png、fig5_stage1_gradnorm_decay.png）；
  6. 新脚本：容器 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/ 下 check_0640_*.py、check_0640_chainA–F.sh、abl_rows_0640.py、mk_0640.sh、mk_0640b.sh，以及 /tmp/mk0640/ 下由 mk_0640.sh 派生的脚本；与实例上的同名文件哈希应一致。

## 重点：新写的重读分析 check_0640_reread2.py
- 这是 12-28 16:00 登记、要在第 20000 步正式用的改进版（固定成员、按加载器精确重放出“上次读到”的步数、对“距上次读到的步数”回归、只用覆盖副本前 1025 个 token（被打分的范围）的窗口判“读到”、单窗口单副本文档的稳健性检验）。这次只在第 18000、19000 步上试跑，要你复核后才正式用。
- 请逐条核对：加载器重放是否忠实于 lm05b/data/loader.py（MixtureLoader._produce：每步 rng([seed, 7919, step]).multinomial(global_seqs, weights)，各数据源按每个 epoch 的排列从游标往后取；global_seqs = 8 × 16 × 2 = 256，seed 1234，权重来自 configs/data/stage1_mix_en55.yaml；代码在实例 /root/autodl-tmp/lm05b/lm05b/data/loader.py，容器里有同样的副本 /home/claude/upload_pkg/lm05b_hybrid_pretrain/lm05b/data/loader.py）；“loader 第 t 步读到的窗口在优化器第 t+1 步训练”这个对应是否对；被打分范围对应的窗口（目标 token p 在窗口 (p−1)//T）是否算对；固定成员、回归（HC1）、分箱和稳健性子集是否写对；输出的解读是否把试跑说成了登记结论。
- 若发现必须改的，请写清楚改法；我会照改成新文件（不改已跑的文件），改后第 20000 步才正式用。

## 怎么访问实例（只读）
- 实例只能经用户 Mac 上 Claude 桌面应用内置浏览器里的 JupyterLab 访问；工具是 mcp__remote-devices__Claude_Browser__browser_repl（用 ToolSearch 加载）。浏览器里已有主智能体的全局函数 sh2、put、getf 和 JT：**不要调用 sh2 和 put，也不要覆盖它们和 JT**。只用 JupyterLab contents API 的 GET 读文件（getf 是只读的，可以用；也可以自己定义 rt_ 开头的全局函数，例如 rt_get(path) 用 fetch GET /api/contents/<path>?content=1，路径相对 /root）。
- 不写实例上的任何文件，不往终端发命令，不启动进程。需要算的东西，把文件内容读回容器，在 /tmp/rt0640 里用 nice 19 算。
- 读大文件时只取需要的部分，或读回容器后再处理（metrics.jsonl 约 1.5 MB，可以整份读）。

## 要重算并判定的
- 第 19000 步验证：千步规则、2000 步判据、合并规则、水平残差；五个领域的降幅、预测降幅、残差、记一笔的线（含维基“连续两次 < −0.0014”这一条和数学这次第一次 < −0.0014）；第 20000 步的各条线（拟合参数见 check_0640_val.py）。
- 训练记录：300 步分段、900 步斜率（这次是正的 +0.0013 ± 0.0015：按 07:05 第 (5) 条是否不提醒）、三条梯度规则、单条跳变；EXPORT 块的 sha 和抄进表的 103 行是否逐位一致、与表里上一行（第 18020 步）接得上。
- 吞吐分窗和 Mann–Whitney 检验是否算对、结论（可测但可以忽略）是否站得住。
- 检查点：第 0 层 A、dt_bias、第 0 层以外最大的 A；L23 pre_mlp_norm 三个条件；第 17000 步的缓存（a_cache_0640.json 与检查点一致、meta 的 sha 与原件一致）；“第 21000 步存盘会删 18000，10:45 要先缓存”是否对。
- 第 0 层：四位小数占比、千步涨幅、三种速度的越线推算（按 00:50 登记的精度口径）、单头基线的线和“到线”判定、是否有头 > 0.95（b095 条件步骤是否判对）；floor2 的进出地板数字。
- 消融：zero、zeroctl、cf、pos、floorall_h0、floorall5、单头 zero/floorall（h0、h5）的配对差和标准误；cf − pos 的配对差（40 个窗口）及 00:50 登记的判法；abl_rows_0640.py 出的表行是否与日志一致（行的 sha 4ffb3d32b8be223d）；交换实验的回拉百分点。
- QK：增益上界、单通道乘积、六层 logit 的 (4a) 判定（L03 的 p99.9 +3.16% 触发加测）、L03 的加测内容（链 A 的 17/49、链 F 的 16/48 和第 117 通道）是否够、L07 是否进 (4b)（固定序列 29.6，20 条序列 30.13）、贡献分解、qkall 和 check_0640_qkpair.py 的分量，以及 02:35 推算（L23 19/51 约第 19200–19700 步成为上界）这次不成立的说法。
- 固定序列（14:40 的线）、汇聚（03:10 第 (5) 条，统一用 doc_sink）、第 0 层以外（22:50 规则、11:15 的三个标记；这次打印条件放宽后印了 54 个头）。
- z-loss 三个条件；正的最大输出 logit 拆分。
- 英文副本：64 篇差中差（登记的是相对 11000 的那一对，这次 +0.0160 ± 0.0108，第 18000 → 19000 步 +0.0374 ± 0.0101），201 篇差中差（非配对、配对、长度 ≥ 256）、登记的重读拆分（check_0640_reread.py）、新写的 reread2 的试跑（见上）、32 篇干净文档的比特/字节和逐篇配对标准误。“之后退回”的证据强度不能写过头；试跑不是登记的检验。
- 接力：relay_status.json 的 phase、warnings，relay.log，主进程是否还在（只读）。
- 报告和条目里的每个数字是否与原始输出一致；措辞是否把测量说成了结论、把描述性说成了登记的检验；下次提醒草稿的线和步骤是否正确、可执行（尤其：h0 三种速度都在第 20000 步越过 0.95，第 20000 步多半要走 03:10 的 0.95 流程，链里要事先写好条件步骤；第 20000 步存盘会删 step_00017000，它的 A 和游标已缓存；第 21000 步存盘会删 step_00018000，10:45 要先缓存）。
- 计划能否达到目标的复核是否站得住（DataDecide-300M 的 32 篇干净英文 0.8384；退火还需的降幅估计）。

## 记录
- 把记录原文直接写到 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/redteam/rt_check_0640.md（中文，Markdown）：开头写日期、复核时间、复核对象、规则依据和做法（只读、怎么访问），然后“结论”（有没有阻断项；逐项写你重算过的判定），再按“阻断 / 重要 / 次要”列发现，每条写证据（文件和行或数字）和建议改法；文末附你核对过的哈希。
- 文件里不要写实例地址、端口、令牌，也不要写名字带 UUID 的环境变量值。
- 只写这一个文件；不改别的文件，不推 GitHub，不删任何东西。
- 完成后回给主智能体：结论一句话，阻断/重要/次要各几条，每条一行摘要。
