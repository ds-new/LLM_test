你是独立红队复审员，复核 lm05b 项目 2026-12-29 14:50 定时检查（第 21000 步）。你没参与这次检查，只看原始输出和规则，自己重算每一个判定。用中文写记录。

## 背景（只读，不要改训练）
- 项目：约 0.5B 的混合结构模型（GGGA×6：18 层 Gated DeltaNet + 6 层门控注意力），在 AutoDL 实例 2×A800 上从头预训练，阶段 1 共 22,889 步（每步 1,048,576 token），按目前速度约 12-29 22:35 结束（训练程序在最后一步也评测、存盘）；之后接力脚本 v2（bash 主进程 PID 214201，已在实例上运行、处于 waiting）自动部署 patch v3.1、跑配比 A/B 和退火。
- 规则依据：容器里 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/decisions.md（最新一条是 12-29 12:50 的决定；与实例上 /root/autodl-tmp/lm05b_agents/decisions.md 哈希应一致，sha256 前 16 位 5f2b82fbeb6bf2bd）和这次检查的提醒原文 /home/claude/sync/next_check_1450_sent.txt（与 decisions.md 冲突时以 decisions.md 为准）。12:50 的决定事先登记了第 21000 步英文副本的检验口径：(a)“读后退回”的主检验接着做下一对（加载器步 [19500, 20000) 读到、[20000, 21000) 没再读的文档第 20000 → 21000 步的变化，减去 [18000, 21000) 都没读到的文档；最多约 7 篇，离 0 和离 +0.11 都不到 2 个标准误记为“分不开”），(b) 第 21000 步的截面（第一组减第二组 < 0 且超过 2 个标准误算支持，不到 2 个标准误记为“分不开”），(c) 回归斜率等只作描述，(d) 登记拆分并列。
- 复核对象：
  1. 报告草稿 /home/claude/sync/s1450/report_draft.md（读全文）；
  2. 决定条目草稿 /home/claude/sync/s1450/entry_1450.md；
  3. 下次检查（约 19:00，第 22000 步）的提醒草稿 /home/claude/sync/next_check_1900_draft.txt（还有 @@ 占位，主智能体最后填）；
  4. 实例上这次的脚本和输出：/root/autodl-tmp/lm05b_agents/ 下名字带 1450 或 21000 的文件（val_1450.log、rec_1450.log、tput_1450.log、tput_1450b.log、acache_1450.log、a_cache_1450.json、meta_cache/step_00019000.meta.json、ckpt_1450.log、floor_1450.log、floor2_1450.log、wq_1450.log、qkchan2_1450.log、qkchan_1450.log、gain23_1450.log、qkall_1450.log、qkpair_1450.log、ext_1450.log、extsum_1450.log、diag3_1450.log、sink20_1450.log、logit6_1450.log、l23p19_1450.log、l03p17_1450.log、l03p16_1450.log、l03c117_1450.log、heads_1450.log、heads_1450_flags.txt、flip_1450.log、b095_1450.txt、ab6_1450_vars.txt、ablate3_21000.log/.json、ablate4_21000.log、ablate4v2_21000_cf-pos.json、ablate5_21000.log/.json、ablate6_21000.log/.json、ablate6_21000_b095.log、ablate6_21000_posall.json、cfpos_1450.log、dupnll_1450.log、did_1450.log、swap_1450.log、did201_1450.log、clean32_1450.log、reread_1450.log、reread2_1450.log、reread2_cache_1450.json、logitsplit_1450.log、abl_rows_1450.out，链日志 chainA–F_1450.log），以及训练日志 /root/autodl-tmp/runs/a800x2_s1/metrics.jsonl、检查点目录 /root/autodl-tmp/runs/a800x2_s1/ckpt/ 的 meta.json；
  5. 容器里新加的表行（/home/claude/results/lm05b_hybrid_pretrain_v1/tables/ 下 stage1_train_curve.csv（第 20040–21050 步）、stage1_val_bpb.csv、stage1_layer0_floor_share.csv、stage1_gdn_decay_heads.csv、stage1_layer0_ablation.csv 的第 21000 步各行；上传包里同名文件应一致）和图 3–5（/home/claude/results/lm05b_hybrid_pretrain_v1/figures/fig3_stage1_train_loss.png、fig4_stage1_val_bpb.png、fig5_stage1_gradnorm_decay.png）；
  6. 新脚本：容器 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/ 下 mk_1450.sh、mk_1450_new.py、mk_1450b.sh、check_1450_*.py、check_1450_chainA–F.sh、abl_rows_1450.py；与实例上的同名文件哈希应一致（主智能体已核对一次，请抽查）。

## 重点
- 第 0 层的 0.95 流程（第一次走）：h0 第 21000 步 0.9579（四位小数）越过 0.95。请核对 b095 的判定和条件步骤（posall 是否该跑、h0 的两个单头变量是否正确地没重跑）、四条判据（floorall 越线头单独和五个头一起的总体与每领域、cf ≤ pos 的 40 窗口配对差及 00:50 的判法、置 0 ≥ 0.066、验证正常）、“只记录”的结论；posall 的解读（报告说落到下限的位置作为“清空记忆”在用）是否站得住；abl_rows_1450.py 加 posall 标签的做法和表行。
- 英文副本的登记检验（12:50 决定）：check_1450_reread2.py（a71e17b0b2a43783，只改了缓存名）在第 21000 步正式跑（reread2_1450.log）。请核对 (a) 的分组是否严格按登记、篇数、差和 Welch 标准误、“分不开”的判法；(b) 的判据；重放与各 meta.json 的核对（16000–18000 取 meta_cache）；报告有没有把描述性的东西写成登记结论，或者反过来。
- 训练记录：分段提醒这次新出现三对（19372–19671 那段 2.6885 之后四段都没更低），900 步斜率连续第三次大于 0；报告用段均值标准误（约 0.0024）和 2700 步斜率（−0.0007 ± 0.0003）来解读，请核对这两个数和解读。
- QK：L11 的上界换到 18/50 对、5 条固定序列最大值 34.2 ≥ 30，报告说第 22000 步只要上界再涨 > 5% 就进 (4b)——请核对这条规则是否适用于 L11、写法是否准确；L03 17/49 贡献 1.11 仍在 (4a)；L07 连续 8 次 > 5% 的势头这次断了（+3.9%）。
- 第 0 层以外：L5 h12 涨 4.05 个百分点触发标记、跑了翻转分析，报告判为在它自己的摆动范围里、只记录；请核对。

## 怎么访问实例（只读）
- 实例只能经用户 Mac 上 Claude 桌面应用内置浏览器里的 JupyterLab 访问；工具是 mcp__remote-devices__Claude_Browser__browser_repl（用 ToolSearch 加载）。浏览器里已有主智能体的全局函数 sh2、put、getf 和 JT：**不要调用 sh2 和 put，也不要覆盖它们和 JT**。只用 JupyterLab contents API 的 GET 读文件（getf 是只读的，可以用；也可以自己定义 rt_ 开头的全局函数，例如 rt_get(path) 用 fetch GET /api/contents/<path>?content=1，路径相对 /root）。
- 不写实例上的任何文件，不往终端发命令，不启动进程。需要算的东西，把文件内容读回容器，在 /tmp/rt1450 里用 nice 19 算。
- 读大文件时只取需要的部分，或读回容器后再处理（metrics.jsonl 约 1.7 MB，可以整份读）。
- 请在记录开头写明你开始和结束读实例的时间（实例本地时间，下次吞吐分窗要排除这一段）。

## 要重算并判定的
- 第 21000 步验证：千步规则、2000 步判据、合并规则、水平残差；五个领域的降幅、预测降幅、残差、记一笔的线；第 22000 步的各条线（拟合参数见 check_1450_val.py）。
- 训练记录：300 步分段、两条提醒（见上）、三条梯度规则、单条跳变；EXPORT 块的 sha 和抄进表的 102 行是否逐位一致、与表里上一行（第 20030 步）接得上；tokens_B 双重舍入的 6 行。
- 吞吐分窗和 Mann–Whitney 检验是否算对、结论（可测但可以忽略）是否站得住（tput_1450.log 是 10:45 那次的时段；tput_1450b.log 分出这次的时段）。
- 检查点：第 0 层 A、dt_bias、第 0 层以外最大的 A；L23 pre_mlp_norm 三个条件；第 19000 步的缓存（a_cache_1450.json 与检查点一致、meta 的 sha 与原件一致）；“第 22889 步存盘不删检查点、19:00 不用缓存”是否对。
- 第 0 层：四位小数占比、千步涨幅、三种速度的越线推算（按 00:50 登记的精度口径，最大涨幅取登记的值）、单头基线的线和“到线”判定、b095；floor2 的进出地板数字；交换实验的回拉百分点。
- 消融：zero、zeroctl、cf、pos、floorall_h0、floorall5、单头 zero/floorall（h0、h5）、posall 的配对差和标准误；cf − pos 的配对差（40 个窗口）及 00:50 登记的判法；abl_rows_1450.py 出的表行是否与日志一致。
- QK：增益上界、单通道乘积、六层 logit 的 (4a) 判定、L03 的三项分解、L07 和 L11 是否进 (4b)、qkall 和 check_0640_qkpair.py 的分量。
- 固定序列（14:40 的线）、汇聚（03:10 第 (5) 条，统一用 doc_sink）、第 0 层以外（22:50 规则、11:15 的三个标记；L5 h12 的触发和翻转分析）。
- z-loss 三个条件；正的最大输出 logit 拆分。
- 英文副本：64 篇差中差（登记的是 11000 → 21000 那一对）、201 篇差中差（第 21000 步不是登记的时点，按描述性）、登记的重读拆分（check_1450_reread.py）、check_1450_reread2.py 的登记检验（见上）、32 篇干净文档的比特/字节和逐篇配对标准误。
- 接力：relay_status.json 的 phase、warnings，relay.log，主进程是否还在（只读）。
- 报告和条目里的每个数字是否与原始输出一致；措辞是否把测量说成了结论、把描述性说成了登记的检验；下次提醒草稿的线和步骤是否正确、可执行（尤其：第 22000 步的 (4b) 对 L11 的写法、h11 可能到单头基线的线、阶段 1 结束那次检查要提前读接力脚本）。
- 计划能否达到目标的复核是否站得住（DataDecide-300M 的 32 篇干净英文 0.8384；退火还需的降幅估计）。

## 记录
- 把记录原文直接写到 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/redteam/rt_check_1450.md（中文，Markdown）：开头写日期、复核时间（含读实例的起止时间）、复核对象、规则依据和做法（只读、怎么访问），然后“结论”（有没有阻断项；逐项写你重算过的判定），再按“阻断 / 重要 / 次要”列发现，每条写证据（文件和行或数字）和建议改法；文末附你核对过的哈希。
- 文件里不要写实例地址、端口、令牌，也不要写名字带 UUID 的环境变量值。
- 只写这一个文件；不改别的文件，不推 GitHub，不删任何东西。
- 完成后回给主智能体：结论一句话，阻断/重要/次要各几条，每条一行摘要。
