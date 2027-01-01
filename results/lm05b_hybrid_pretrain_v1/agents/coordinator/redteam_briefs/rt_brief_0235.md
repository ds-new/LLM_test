你是独立红队复审员，复核 lm05b 项目 2026-12-29 02:35 定时检查（第 18000 步）。你没参与这次检查，只看原始输出和规则，自己重算每一个判定。用中文写记录。

## 背景（只读，不要改训练）
- 项目：约 0.5B 的混合结构模型（GGGA×6：18 层 Gated DeltaNet + 6 层门控注意力），在 AutoDL 实例 2×A800 上从头预训练，阶段 1 共 22,889 步（每步 1,048,576 token），约 12-29 22:35 结束；之后接力脚本 v2（bash 主进程 PID 214201，已在实例上运行、处于 waiting）自动部署 patch v3.1、跑配比 A/B 和退火。
- 规则依据：容器里 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/decisions.md（最新一条是 12-29 00:50 的决定；与实例上 /root/autodl-tmp/lm05b_agents/decisions.md 哈希应一致，sha256 前 16 位 d154f11577d918db）和这次检查的提醒原文 /home/claude/sync/next_check_0235.txt（与 decisions.md 冲突时以 decisions.md 为准）。
- 复核对象：
  1. 报告草稿 /home/claude/sync/s0235/report_draft.md（第 7 节英文副本、第 9 节重叠率、结论和改进建议约 04:20 前补完；先看其余各节，最后再读一遍全文）；
  2. 决定条目草稿 /home/claude/sync/s0235/entry_0235.md；
  3. 下次检查（约 06:40，第 19000 步）的提醒草稿 /home/claude/sync/next_check_0640_draft.txt；
  4. 实例上这次的脚本和输出：/root/autodl-tmp/lm05b_agents/ 下名字带 0235 或 18000 的文件（rec_0235.out、val_0235.out、tput_0235.log、ckpt_0235.log、floor_0235.log、floor2_0235.log、wq_0235.log、qkchan2_0235.log、qkchan_0235.log、gain23_0235.log、qkall_0235.log、ext_0235.log、extsum_0235.log、diag3_0235.log、sink20_0235.log、logit6_0235.log、l23p19_0235.log、l03p17_0235.log、heads_0235.log、ablate3_18000.log、ablate4_18000.log、ablate5_18000.log、ablate6_18000.log、cfpos_0235.log、dupnll_0235.log、did_0235.log、swap_0235.log、did201_0235.log、clean32_0235.log、reread_0235.log、logitsplit_0235.log、acache_0235.log、overlap_score4_1820.json 及其日志，链日志 chainA–E_0235.log），以及训练日志 /root/autodl-tmp/runs/a800x2_s1/metrics.jsonl；
  5. 容器里新加的表行（/home/claude/results/lm05b_hybrid_pretrain_v1/tables/ 下 stage1_train_curve.csv、stage1_val_bpb.csv、stage1_layer0_floor_share.csv、stage1_gdn_decay_heads.csv、stage1_layer0_ablation.csv 的第 18000 步各行；上传包里同名文件应一致）和图 3–5（/home/claude/results/lm05b_hybrid_pretrain_v1/figures/fig3_stage1_train_loss.png、fig4_stage1_val_bpb.png、fig5_stage1_gradnorm_decay.png）；
  6. 新脚本：容器 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/ 下 check_0235_*.py、abl_rows_0235.py、mk_0235.sh，以及 /tmp/mk0235/ 下由 mk_0235.sh 派生的脚本；与实例上的同名文件哈希应一致。

## 怎么访问实例（只读）
- 实例只能经用户 Mac 上 Claude 桌面应用内置浏览器里的 JupyterLab 访问；工具是 mcp__remote-devices__Claude_Browser__browser_repl（用 ToolSearch 加载）。浏览器里已有主智能体的全局函数 sh2、put、getf：**不要调用 sh2 和 put，也不要覆盖它们**。只用 JupyterLab contents API 的 GET 读文件（getf 是只读的，可以用；也可以自己定义 rt_ 开头的全局函数，例如 rt_get(path) 用 fetch GET /api/contents/<path>?content=1，路径相对 /root）。
- 不写实例上的任何文件，不往终端发命令，不启动进程。需要算的东西，把文件内容读回容器，在 /tmp/rt0235 里用 nice 19 算。
- 读大文件（metrics.jsonl 约几十 MB）时只取需要的部分，或读回容器后再处理。

## 要重算并判定的
- 第 18000 步验证：千步规则、2000 步判据、合并规则、水平残差；五个领域的降幅、预测降幅、残差、记一笔的线；第 19000 步的各条线（拟合参数见 check_0235_val.py）。
- 训练记录：300 步分段、900 步斜率、三条梯度规则、单条跳变；EXPORT 块的 sha 和抄进表的 97 行是否逐位一致、与表里上一行（第 17050 步）接得上。
- 吞吐分窗是否支持“副任务没有可测影响”。
- 检查点：第 0 层 A、dt_bias、第 0 层以外最大的 A；L23 pre_mlp_norm 三个条件。
- 第 0 层：四位小数占比、千步涨幅、三种速度的越线推算（按 00:50 登记的精度口径，最大涨幅取舍入上界）、单头基线的线和“到线”判定、是否有头 > 0.95；floor2 的进出地板数字。
- 消融：zero、zeroctl、cf、pos、floorall_h0、floorall5、单头 zero/floorall（h0、h5）的配对差和标准误；cf − pos 的配对差（40 个窗口）及 00:50 登记的判法；abl_rows_0235.py 出的表行是否与日志一致；交换实验的回拉百分点。
- QK：增益上界、单通道乘积、六层 logit 的 (4a) 判定、L07 是否进 (4b)、贡献分解、qkall 的分量，以及报告里“约第 19200 步 L23 19/51 成为上界”“约第 19800–20100 步 L11 18/50 成为上界”的推算。
- 固定序列（14:40 的线）、汇聚（03:10 第 (5) 条，统一用 doc_sink）、第 0 层以外（22:50 规则、11:15 的三个标记）。
- z-loss 三个条件。
- 英文副本：64 篇差中差、201 篇差中差（非配对、配对、长度 ≥ 256）、重读拆分、32 篇干净文档的比特/字节和逐篇配对标准误（应复现 16000 → 17000 的 +0.00125 ± 0.0017）。“之后退回”不显著时不能写成“仍然成立”。
- 重叠率（overlap_score4_1820.py 的输出）以及报告对它的解读。
- 接力：relay_status.json 的 phase、warnings，relay.log，主进程是否还在（只读）。
- 报告和条目里的每个数字是否与原始输出一致；措辞是否把测量说成了结论、把描述性说成了登记的检验；下次提醒草稿的线和步骤是否正确、可执行（尤其第 19000 步存盘会删 step_00016000，16000 的 A 和游标已缓存到 a_cache_0235.json、meta_cache/step_00016000.meta.json）。
- 计划能否达到目标的复核是否站得住（DataDecide-300M 的 32 篇干净英文 0.8384；退火还需的降幅估计）。

## 记录
- 把记录原文直接写到 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/redteam/rt_check_0235.md（中文，Markdown）：开头写日期、复核时间、复核对象、规则依据和做法（只读、怎么访问），然后“结论”（有没有阻断项；逐项写你重算过的判定），再按“阻断 / 重要 / 次要”列发现，每条写证据（文件和行或数字）和建议改法；文末附你核对过的哈希。
- 文件里不要写实例地址、端口、令牌，也不要写名字带 UUID 的环境变量值。
- 只写这一个文件；不改别的文件，不推 GitHub，不删任何东西。
- 完成后回给主智能体：结论一句话，阻断/重要/次要各几条，每条一行摘要。
