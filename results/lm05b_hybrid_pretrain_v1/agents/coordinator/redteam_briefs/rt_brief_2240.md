你是独立红队复审员，复核 lm05b 项目 2026-12-29 22:40 的定时检查——阶段 1 结束那次（第 22889 步）。你没参与这次检查，只看原始输出和规则，自己重算每一个判定。用中文写记录。

## 背景（只读，不要改训练）
- 项目：约 0.5B 的混合结构模型（GGGA×6：18 层 Gated DeltaNet + 6 层门控注意力），在 AutoDL 实例 2×A800 上从头预训练。阶段 1 共 22,889 步（每步 1,048,576 token），12-29 22:35:25 第 22889 步评测完、22:35:35 存盘（KEEP）。接力脚本 v2（bash 主进程 PID 214201）随后自动：22:39:29 stage1_done → 部署 patch v3.1（deployed）→ 22:41:51 preflight_ok → 给 step_00022889 打分 → 22:42:43 开跑 A 臂（400 步，到第 23289 步）。之后还有 B、A_rep 两个臂、ab_decide_v2.py 和 5,723 步退火。
- 规则依据：容器里 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/decisions.md（最新一条是 12-29 21:10 的决定；与实例上 /root/autodl-tmp/lm05b_agents/decisions.md 应一致，sha256 前 16 位 a4d54029dde1a21e）和这次检查的提醒原文 /home/claude/sync/s1900/next_check_2240_sent.txt（与 decisions.md 冲突时以 decisions.md 为准）。21:10 的决定事先登记了这次的顺序、只用 CPU 的规则、代码状态按哈希判、889 步折算后的各条线、英文副本 (a)(b)(c)(d) 和 201 篇在第 22889 步的口径、验证的线。
- 复核对象：
  1. 报告草稿 /home/claude/sync/s2240/report_draft.md（读全文；主智能体可能还在补最后几节，以你读时的版本为准）；
  2. 决定条目草稿 /home/claude/sync/s2240/entry_2240.md 和决定单草稿 /home/claude/sync/s2240/decision_2240_draft.md（若已写出）；
  3. 实例上这次的脚本和输出：/root/autodl-tmp/lm05b_agents/ 下名字带 2240 或 22889 的文件（mk_2240.sh、mk_2240_new.py、mk_2240b.sh、check_2240_*.py、check_2240_chainA–F.sh、chainA–F_2240.log，以及 val_2240.log、rec_2240.log、tput_2240.log、ckpt_2240.log、floor_2240.log、floor2_2240.log、wq_2240.log、qkchan2_2240.log、qkchan_2240.log、gain23_2240.log、qkall_2240.log、qkpair_2240.log、ext_2240.log、extsum_2240.log、diag3_2240.log、sink20_2240.log、logit6_2240.log、l23p19_2240.log、l03p17_2240.log、l03p16_2240.log、l03c117_2240.log、heads_2240.log、heads_2240_flags.txt、b095_2240.txt、ab6_2240_vars.txt、ablate3_22889.*、ablate4*_22889*、ablate5_22889*、ablate6_22889*、cfpos_2240.log、dupnll_2240.log、did_2240.log、swap_2240.log、did201_2240.log、clean32_2240.log、reread_2240.log、reread2_2240.log、reread2_cache_2240.json、adesc_2240.log、logitsplit_2240.log、abl_rows_2240.py、abl_rows_2240.out、gpu_*_2240.txt），训练日志 /root/autodl-tmp/runs/a800x2_s1/metrics.jsonl、检查点目录 /root/autodl-tmp/runs/a800x2_s1/ckpt/；接力目录 /root/autodl-tmp/lm05b_agents/relay_v2/（relay.log、relay_status.json、deploy.log、r12.log、s1_22889_dedup.json、ab_A.log 等，只读；relay_status.json、relay.env 和接力日志里有实例标识，记录里不要抄）；部署后的代码 /root/autodl-tmp/lm05b/（lm05b/config.py、lm05b/model/gdn.py、lm05b/data/loader.py、lm05b/train.py 的哈希）；
  4. 容器里新加的表行（/home/claude/results/lm05b_hybrid_pretrain_v1/tables/ 下 stage1_train_curve.csv 的第 22050–22880 步、stage1_val_bpb.csv 的第 22889 步、stage1_layer0_floor_share.csv 和 stage1_gdn_decay_heads.csv 的第 22889 步、stage1_layer0_ablation.csv 的第 22889 步；上传包里同名文件应一致）和图 3–5（/home/claude/results/lm05b_hybrid_pretrain_v1/figures/ 下 fig3_stage1_train_loss.png、fig4_stage1_val_bpb.png、fig5_stage1_gradnorm_decay.png，若已重画）；
  5. 新脚本：容器 /home/claude/sync/s2240/mk_2240b.sh 与实例上的同名文件，以及上传包 agents/ 下的 mk_2240.sh、mk_2240_new.py（与实例应一致；主智能体已核对 20 个派生的 check_2240_* 与容器里的试派生逐个相同，请抽查；派生的哈希表在容器 /tmp/h2240_instance.txt，容器的试派生在 /tmp/t2240b/）；
  6. 下一次检查（A 臂打完分后那次）的提醒草稿 /home/claude/sync/s2240/next_check_A_draft.txt（@@ 开头的占位要等你的记录出来再填：决定的时刻和你读实例的时段）。表行的来源：容器 /home/claude/sync/s2240/abl_rows_2240.txt（11 行，sha 8b76ed5d2415f2c6，应与实例上 abl_rows_2240.out 里 22889 开头的 11 行一致）、/home/claude/sync/s2240/export_2240.txt（训练记录 EXPORT 块）。
- 你复核期间 A 臂可能跑完并打分（约 00:21–00:25，relay_status.json 会出现 clean32_drop_A）：读到了就在记录里并列写出，但它不是这次检查的复核对象。

## 重点
- 顺序和只用 CPU：21:10 登记的是验证记录一出现就派生、先判验证；链 A–F 要等代码状态清楚（四个文件的哈希全是 v3.1 且 phase 到 deployed 之后）。主智能体 22:41:47 派生、22:41:48 判验证（正常），22:42:57 记下四个哈希（全是 v3.1，phase 已到 ab_A），22:43:42 开跑链 A–F。请核对时间顺序、哈希、nvidia-smi compute-apps 的读数（开跑前、开跑后约 2 分钟、did201 开始后）里有没有检查进程；接力在打分、每个臂开始前都会查 GPU 空闲（relay_after_stage1_v2.sh 第 143、211 行），A 臂开跑和 A 臂打分有没有受检查影响。
- 验证：第 22889 步 0.951945，正常；889 步降 0.001819（预测 0.000915）；2000 步判据正常；五个领域都比预测多降。请按 check_2240_val.py 和 21:10 登记的线核对（val 输出里 “1000-step / 2000-step” 实际是 889 / 1889 步，末段 “lines for 22889” 不用）。
- 训练记录：新出现的一对提醒 (21772, 22071)/(22072, 22371)、22372–22671 的 2.6784 新低、900 步斜率 −0.0053 ± 0.0017、2700 步斜率（容器按表算 −0.0012 ± 0.0003）、梯度三条规则、第 22410 步那条越线。
- 第 0 层：h0 0.9811（> 0.95），0.95 流程第三次走；h4 0.8021、h5 0.8855、h11 0.9232、h14 0.9025；五个头这 889 步都在涨。请核对 b095 的判定、四条判据（floorall、cf ≤ pos 的三分判法、置 0 ≥ 0.066、验证正常）、只记录的结论；单头基线的线（h4 0.9025、h11 0.9275、h14 0.9315）和 ab6_2240_vars.txt。
- QK：(4a) 用 check_0850_logit6.py 自带的每千步折算判（不要折两次）；L03 17/49 的 11:15 贡献线；(4b) L11 层上界 > 9.356、L07 > 7.102 且 5 条固定序列最大值 ≥ 30（舍入边界时用不四舍五入的值，比值 1.04445）；qkall 用 check_2240_qkall.py 的折算；14:40 的线（固定序列最大值 889 步涨 > 2.667 或 > 40）。
- 汇聚（doc_sink > 0.75，或 889 步涨 ≥ 0.02667 且第 22000 步那次也 ≥ 0.03）、第 0 层以外（heads 的 (i)(ii)(iii)，(iii) 按 1000/889 折算；L5 h12）、L23 pre_mlp_norm 三个条件（norm 组线 22.225%）、z-loss 三个条件。
- 英文副本：64 篇登记的一对 11000 → 22889；201 篇第 22889 步是 03:10 第 (6) 条登记的最后时点（非配对、配对、≥ 256 token 子集，按 2 个标准误判有没有可测的净差）；check_2240_reread.py 的登记拆分；check_2240_reread2.py 的 (a)（读 “==== as of 22889” 一节的 (22000 → 22889) 那一行；“as of 22000” 一节的 (21000 → 22000) 应复现 19:00 的 +0.1153 ± 0.0210）、(b)、(c)；adesc_2240.log 的 Welch 自由度、t、p、留一；32 篇干净文档（check_0235_clean32.py）与接力 s1_22889_dedup.json 的 clean32 并列（接力的打分在 GPU 上，口径可能不完全相同）。
- 计划能否达到目标：DataDecide-300M 在 32 篇干净英文上 0.8384；阶段 1 结束的值和退火还需要的降幅；A 臂结果出来前能说什么、不能说什么。
- 下一次检查的时间估计（A 臂 400 步大约何时打完分）和那次要核对的事项是否合理。

## 怎么访问实例（只读）
- 实例只能经用户 Mac 上 Claude 桌面应用内置浏览器里的 JupyterLab 访问；工具是 mcp__remote-devices__Claude_Browser__browser_repl（用 ToolSearch 加载）。浏览器里已有主智能体的全局函数 sh2、put、getf 和 JT：**不要调用 sh2 和 put，也不要覆盖它们和 JT**。只用 JupyterLab contents API 的 GET 读文件（getf 是只读的，可以用；也可以自己定义 rt_ 开头的全局函数，例如 rt_get(path) 用 fetch GET /api/contents/<path>?content=1，路径相对 /root）。
- 不写实例上的任何文件，不往终端发命令，不启动进程。需要算的东西，把文件内容读回容器，在 /tmp/rt2240 里用 nice 19 算。接力正在用两张卡训练 A 臂：不要做任何会占 GPU 的事。
- 读大文件时只取需要的部分，或读回容器后再处理。
- 请在记录开头写明你开始和结束读实例的时间（实例本地时间，以服务器响应头的 Date 为准；下次吞吐分窗要排除这一段）。

## 记录
- 把记录原文直接写到 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/redteam/rt_check_2240.md（中文，Markdown）：开头写日期、复核时间（含读实例的起止时间）、复核对象、规则依据和做法，然后“结论”（有没有阻断项；逐项写你重算过的判定），再按“阻断 / 重要 / 次要”列发现，每条写证据（文件和行或数字）和建议改法；文末附你核对过的哈希。
- 文件里不要写实例地址、端口、令牌，也不要写名字带 UUID 的环境变量值。
- 只写这一个文件；不改别的文件，不推 GitHub，不删任何东西。
- 完成后回给主智能体：结论一句话，阻断/重要/次要各几条，每条一行摘要。
