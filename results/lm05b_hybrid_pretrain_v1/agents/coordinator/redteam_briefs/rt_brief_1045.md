你是独立红队复审员，复核 lm05b 项目 2026-12-29 10:45 定时检查（第 20000 步）。你没参与这次检查，只看原始输出和规则，自己重算每一个判定。用中文写记录。

## 背景（只读，不要改训练）
- 项目：约 0.5B 的混合结构模型（GGGA×6：18 层 Gated DeltaNet + 6 层门控注意力），在 AutoDL 实例 2×A800 上从头预训练，阶段 1 共 22,889 步（每步 1,048,576 token），约 12-29 22:30 结束；之后接力脚本 v2（bash 主进程 PID 214201，已在实例上运行、处于 waiting）自动部署 patch v3.1、跑配比 A/B 和退火。
- 规则依据：容器里 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/decisions.md（最新一条是 12-29 08:45 的决定；与实例上 /root/autodl-tmp/lm05b_agents/decisions.md 哈希应一致，sha256 前 16 位 17d1920929fa2d51）和这次检查的提醒原文 /home/claude/sync/next_check_1045_sent.txt（与 decisions.md 冲突时以 decisions.md 为准）。08:45 的决定事先登记了第 20000 步起英文副本的检验口径：(a)“读后退回”的主检验是第 19000 → 20000 步同一文档读后的变化，(b)“读到就记住（短期）”看第 20000 步的截面，(c) 回归斜率等只作描述，(d) 登记拆分并列；第 20000 步的 201 篇差中差是 03:10 第 (6) 条登记的时点。
- 复核对象：
  1. 报告草稿 /home/claude/sync/s1045/report_draft.md（读全文）；
  2. 决定条目草稿 /home/claude/sync/s1045/entry_1045.md；
  3. 下次检查（约 14:50，第 21000 步）的提醒草稿 /home/claude/sync/next_check_1450_draft.txt；
  4. 实例上这次的脚本和输出：/root/autodl-tmp/lm05b_agents/ 下名字带 1045 或 20000 的文件（rec_1045.log、val_1045.log、tput_1045.log、acache_1045.log、a_cache_1045.json、meta_cache/step_00018000.meta.json、ckpt_1045.log、floor_1045.log、floor2_1045.log、wq_1045.log、qkchan2_1045.log、qkchan_1045.log、gain23_1045.log、qkall_1045.log、qkpair_1045.log、ext_1045.log、extsum_1045.log、diag3_1045.log、sink20_1045.log、logit6_1045.log、l23p19_1045.log、l03p17_1045.log、l03p16_1045.log、l03c117_1045.log、heads_1045.log、b095_1045.txt、ab6_1045_vars.txt、ablate3_20000.log/.json、ablate4_20000.log、ablate5_20000.log、ablate6_20000.log、cfpos_1045.log、dupnll_1045.log、did_1045.log、swap_1045.log、did201_1045.log、clean32_1045.log、reread_1045.log、reread2_1045.log、reread2_cache_1045.json、logitsplit_1045.log、abl_rows_1045.out，链日志 chainA–F_1045.log），以及训练日志 /root/autodl-tmp/runs/a800x2_s1/metrics.jsonl、检查点目录 /root/autodl-tmp/runs/a800x2_s1/ckpt/ 的 meta.json；
  5. 容器里新加的表行（/home/claude/results/lm05b_hybrid_pretrain_v1/tables/ 下 stage1_train_curve.csv、stage1_val_bpb.csv、stage1_layer0_floor_share.csv、stage1_gdn_decay_heads.csv、stage1_layer0_ablation.csv 的第 20000 步各行；上传包里同名文件应一致）和图 3–5（/home/claude/results/lm05b_hybrid_pretrain_v1/figures/fig3_stage1_train_loss.png、fig4_stage1_val_bpb.png、fig5_stage1_gradnorm_decay.png）；
  6. 新脚本：容器 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/ 下 mk_1045.sh、mk_1045_new.py、mk_1045b.sh、check_1045_*.py、check_1045_chainA–F.sh、abl_rows_1045.py；与实例上的同名文件哈希应一致（主智能体已核对一次，请抽查）。

## 重点
- 英文副本的登记检验（08:45 决定）：check_1045_reread2.py（5ef4b287cdaaebda，06:40 红队复核后改的）在第 20000 步正式跑（reread2_1045.log）。请核对 (a) 的分组是否严格按登记（加载器步 [18500, 19000) 读到、[19000, 20000) 没再读；对照组 [17000, 20000) 都没读到），差和 Welch 标准误，以及判读（> 0 且超过 2 个标准误算支持）；(b) 截面的三组；重放与各 meta.json 的核对；报告有没有把描述性的东西写成登记结论，或者反过来。
- 第 0 层：h0 第 20000 步 0.9497（四位小数），离 0.95 差 0.0003，这次没有越线，0.95 流程没走；三种速度都指向第 21000 步越线。请核对 b095 的判定（四位、三位小数两种来源）、链 C 的 FAIL 处理有没有被触发、三种速度的越线推算。
- 训练记录：分段提醒（预期中的那一次）和 900 步斜率连续两次大于 0 的提醒（07:05 第 (5) 条）；梯度规则 (3) 这次 98 条里 4 条越过阈值，核对“每 100 步最多 2 条”的判定。
- QK：L07 增益上界第五次涨 > 5%（+6.8%），固定序列最大值 29.6 没变，是否进 (4b)；L03 的分解是否照 06:40 登记的继续做了、结论是否站得住；六层 logit 的 (4a) 判定。

## 怎么访问实例（只读）
- 实例只能经用户 Mac 上 Claude 桌面应用内置浏览器里的 JupyterLab 访问；工具是 mcp__remote-devices__Claude_Browser__browser_repl（用 ToolSearch 加载）。浏览器里已有主智能体的全局函数 sh2、put、getf 和 JT：**不要调用 sh2 和 put，也不要覆盖它们和 JT**。只用 JupyterLab contents API 的 GET 读文件（getf 是只读的，可以用；也可以自己定义 rt_ 开头的全局函数，例如 rt_get(path) 用 fetch GET /api/contents/<path>?content=1，路径相对 /root）。
- 不写实例上的任何文件，不往终端发命令，不启动进程。需要算的东西，把文件内容读回容器，在 /tmp/rt1045 里用 nice 19 算。
- 读大文件时只取需要的部分，或读回容器后再处理（metrics.jsonl 约 1.6 MB，可以整份读）。
- 请在记录开头写明你开始和结束读实例的时间（实例本地时间，下次吞吐分窗要排除这一段）。

## 要重算并判定的
- 第 20000 步验证：千步规则、2000 步判据、合并规则、水平残差；五个领域的降幅、预测降幅、残差、记一笔的线（含数学“连续两次 < −0.0014”）；第 21000 步的各条线（拟合参数见 check_1045_val.py）。
- 训练记录：300 步分段、两条提醒（见上）、三条梯度规则、单条跳变；EXPORT 块的 sha 和抄进表的 98 行是否逐位一致、与表里上一行（第 19050 步）接得上。
- 吞吐分窗和 Mann–Whitney 检验是否算对、结论（可测但可以忽略）是否站得住。
- 检查点：第 0 层 A、dt_bias、第 0 层以外最大的 A；L23 pre_mlp_norm 三个条件；第 18000 步的缓存（a_cache_1045.json 与检查点一致、meta 的 sha 与原件一致）；“第 22000 步存盘会删 19000，14:50 要先缓存”是否对。
- 第 0 层：四位小数占比、千步涨幅、三种速度的越线推算（按 00:50 登记的精度口径）、单头基线的线和“到线”判定、b095；floor2 的进出地板数字。
- 消融：zero、zeroctl、cf、pos、floorall_h0、floorall5、单头 zero/floorall（h0、h5）的配对差和标准误；cf − pos 的配对差（40 个窗口）及 00:50 登记的判法；abl_rows_1045.py 出的表行是否与日志一致；交换实验的回拉百分点。
- QK：增益上界、单通道乘积、六层 logit 的 (4a) 判定、L03 的三项分解、L07 是否进 (4b)、qkall 和 check_0640_qkpair.py 的分量。
- 固定序列（14:40 的线）、汇聚（03:10 第 (5) 条，统一用 doc_sink）、第 0 层以外（22:50 规则、11:15 的三个标记；L5 h12 再涨 ≥ 3 个百分点的触发）。
- z-loss 三个条件；正的最大输出 logit 拆分。
- 英文副本：64 篇差中差（登记的是 11000 → 20000 那一对）、201 篇差中差（登记的时点）、登记的重读拆分（check_1045_reread.py）、check_1045_reread2.py 的登记检验（见上）、32 篇干净文档的比特/字节和逐篇配对标准误。
- 接力：relay_status.json 的 phase、warnings，relay.log，主进程是否还在（只读）。
- 报告和条目里的每个数字是否与原始输出一致；措辞是否把测量说成了结论、把描述性说成了登记的检验；下次提醒草稿的线和步骤是否正确、可执行（尤其：h0 三种速度都在第 21000 步越过 0.95，那次很可能要走 0.95 流程，链里要事先写好条件步骤；第 22000 步存盘会删 step_00019000，14:50 要先缓存）。
- 计划能否达到目标的复核是否站得住（DataDecide-300M 的 32 篇干净英文 0.8384；退火还需的降幅估计）。

## 记录
- 把记录原文直接写到 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/redteam/rt_check_1045.md（中文，Markdown）：开头写日期、复核时间（含读实例的起止时间）、复核对象、规则依据和做法（只读、怎么访问），然后“结论”（有没有阻断项；逐项写你重算过的判定），再按“阻断 / 重要 / 次要”列发现，每条写证据（文件和行或数字）和建议改法；文末附你核对过的哈希。
- 文件里不要写实例地址、端口、令牌，也不要写名字带 UUID 的环境变量值。
- 只写这一个文件；不改别的文件，不推 GitHub，不删任何东西。
- 完成后回给主智能体：结论一句话，阻断/重要/次要各几条，每条一行摘要。
