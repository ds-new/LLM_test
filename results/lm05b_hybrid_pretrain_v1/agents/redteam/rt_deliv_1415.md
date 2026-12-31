# 红队审查：patch v3.1、退火配比 A/B 设计、接力脚本、DataDecide 转换（12-28，只读）

做法：四样东西只读，列出的文件一个都没改。所有实验都在容器的 /tmp/rt1415/ 下用副本跑（CPU，torch 2.8.0，transformers 5.27.1，pytest 9.1.1），没连实例，没联网。

没能验证的有：GPU 路径（编译后的无梯度前向、fla、FA2），实例上的 shell 环境和常驻进程，eval_dedup_en.py（还没写），真实 step_00022889 的 meta。

## 一、结论速览

**v3.1 本身没有阻断，可以按 PATCH=v31 部署。** 对训练的影响：
- CPU 上实测三种情况，模型和优化器状态都与 v3 逐位相同，也没有死锁：单进程；2 rank gloo DDP；在 rank 1 上故意让按源前向抛异常。
- Dynamo 缓存条目不增加。
- 显存峰值按路径分析不变，开销约 0.3%。
- 有两处日志口径要登记：P1、P2。

**启动接力之前必须改或定的三件事：**
1. **D1：臂 C 可以被选中，而指标天然偏向 C。**
   - 五个验证集都是阶段 1 各源的留出切分，C 正好在这些分布上训练。
   - C 能凭 E 胜出；在英文更差时，也能凭 M5 把 A、B 挤出候选（已用自造输入复现）。
   - C 胜出就等于不做高质量退火，而且英文源累计读到约 2.57 遍，超过 2.5。数据闸门只算本阶段，看不出这一点。
   - 处理：要么把 C 改成只记录的对照，要么请用户明确同意这种可能。
2. **R1：接力脚本没有清掉 AUTO_SHUTDOWN。** 从带 AUTO_SHUTDOWN=1 的 shell 启动时，run_train.sh 会在第一臂结束后关机（模拟里已复现这个变量传到 run_train.sh）。一行就能修。
3. **R6、R7：去副本分数的接口，以及 ab_decide.py 的健壮性。**
   - 接力把 eval_dedup_en.py 的 stdout 直接当 JSON，可模型第一次前向会往 stdout 打印 "[model] attention backend …"。这种输入会让 ab_decide 抛 JSONDecodeError，接力停在"决定"这一步，GPU 空等。
   - 遇到 NaN 时，ab_decide 要么崩溃，要么把坏掉的臂 A 选中。

**另一个实质问题（D2）：A/B 回答不了"少重复"。** 不改也能跑，但：
- 400 步里 A 只读到英文 HQ 切片的 12.7%，B 只读到 7.0%，没有任何文档被读第二次。
- 所以 B 对 A 测到的只是"英文少一半"。B 只能靠 0.002 的平手偏好胜出。
- 3 臂内有更干净的方案：用 A_rep 子集臂替换 C，见 D2。

**接力脚本的控制流在打桩模拟里完整走通**：参数、z-loss、退出状态行、KEEP/optim 检查、臂终点步 23289、只删臂的 optim.pt、平均命令都对。主要风险：
- pgrep 子串匹配可能让接力永远等，或拦下部署（R2）。
- 任何一臂失败就整个停下，与登记的规则 3 不一致（R3）。
- 所有闸门都等阶段 1 结束后才跑（R4）。
- 不能重跑（R5）。
- 没有 source lm05b_env.sh（R8）。

**DataDecide 转换**：
- 映射与 OLMo-1 语义一致。
- "独立前向"和转换共用全部假设，只能证明改名和拆分没写错。
- 建议加 RoPE 约定和 q/k/v 顺序的反向对照，并把打印改成断言。
- BPB 口径基本公平，有几处小偏差要写明。

## 二、发现表

"属实"指我用代码或实测确认；"存疑"指推断或无法实测。

| 编号 | 对象 | 发现（事实／推断） | 证据 | 属实/存疑 | 严重程度 | 建议改法 |
|---|---|---|---|---|---|---|
| P1 | v3.1 第 0 层探针 | 事实：l0gate/L00_G/{floor,below5}_share_h* 取自 5 个验证领域各自第 0 个窗口的前 1024 token，共 5,120 个位置，各领域等权。登记的 0.95 预案用的是"按阶段 1 token 频率加权的落在下限上的比例"。第 0 层的 g 只取决于 token id。推断：两种口径的数值不同；探针值如果被拿去和 0.95 线比会误判；退火换了配比之后，两者都不是退火时实际落在下限上的比例 | train.py:154-168、394-406；gdn.py:303-308；decisions.md:141（10:20 "New exact metric"）、149（03:10 第 2 条） | 口径不同属实；影响为推断 | 低 | 登记"l0gate 只看趋势，不对 0.95 线"。更好：在进程内按词表逐 id 算 g（65,536×16，一次小前向），同时给阶段 1 频率和退火配比频率两种加权 |
| P2 | v3.1 训练行诊断 | 事实：常规诊断（训练批第 0 行的前 1024 token）也走 gdn.py 的新分支，记成 diag/L00_G/floor_share_h* 和 below5_share_h*，和 l0gate/* 并存（我的 CPU 运行里两种前缀都出现）。推断：这是单行随机样本，噪声大，容易与探针值混淆 | gdn.py:303-308；train.py:396；/tmp/rt1415/exp/cmp/runs/v31_single/metrics.jsonl | 属实 | 低 | 只在探针调用时计算（加一个开关），或约定只读 l0gate/* |
| P3 | v3.1 按源训练 loss | 事实：它是该步 CE（不含 z-loss）在更新前同一套权重、同一组微批上的分解。CPU 上，加权均值与该步 train/loss 的相对差最大为 2.1e-7（单进程，每步都算）和 7e-8（2 rank）。记录步是循环里 step%100==0 的下一步（≡1 mod 100）；train/loss 是 10 步均值，记在 10 的倍数步上。推断：GPU 上它是另一次前向（无梯度编译图、F.cross_entropy 对融合 CE、bf16），只能精确到数值噪声；单步约 1M token，小源（权重 0.16，约 17 万 token）的单点噪声约在 0.01 量级 | train.py:311-329、357-386 | CPU 上属实；GPU 数值差存疑 | 信息 | 不要把 train_src 和同一步的 train/loss 直接对账；需要对账时临时设 log_interval=1 |
| P4 | deploy_v31.sh 部分失败 | 事实：逐个文件 os.replace，跨文件不是原子的，顺序是 config→train→loader→gdn…。如果停在 train.py 之后、loader.py 之前，v3.1 的 train.py 会去读旧 Batch 没有的 batch.sources，第一步就 AttributeError。接力对任何失败都报 "refused (nothing changed)"。重跑 deploy_v31.sh 可以补齐（幂等已实测）。推断：发生概率很低（磁盘满或被杀） | deploy_v31.sh:29-41；relay_after_stage1.sh:49；train.py:311 | 读代码属实；概率存疑 | 低 | 先把 9 个 .new 全部写好再逐个 replace；失败信息改成"可能已部分部署，请重跑 deploy_v31.sh" |
| P5 | v3.1 测试覆盖 | 事实：QK 用例里 lr_mult_scalar=1，漏乘这个系数测不出来；没有 DDP、出错关闭路径和 GPU 路径的用例；接力只跑 test_train_e2e 和 test_v31（共 8 个，CPU）。DDP 和出错路径我补测了，都通过（见第三部分） | tests/test_v31.py:93-119；relay:51-52 | 属实 | 低 | 加一个 lr_mult_scalar=0.5 的用例；把 2 rank gloo 加注入异常的测试收进 tests。可选：第一臂之前跑 scripts/smoke_test.sh（--set z_loss=1e-4 source_loss_interval=10，约 20 分钟） |
| P6 | v3.1 QK 增益衰减的幅度 | 事实：只选中 6 个注意力层的 q_norm/k_norm，共 12 个张量，都在 AdamW 的 "norm" 组、wd=False。衰减量 = lr×lr_mult_scalar×scale×wd，正好是该组学习率乘 wd。默认 0 时逐位无影响。计算：1-sqrt 调度下 Σscale≈N/3，完整退火约 1,908，臂约 133；wd=0.1 时，完整退火的累计因子 exp(−4e-3×0.1×1908)≈0.47，臂里约 0.95。它作用于全部 6 层，不是"碰线的那一层" | train.py:144-151、295-298、344-345；model.py:338-339；build.py:41-50 | 属实 | 信息 | 若启用，按上式定 wd 值并登记；写明作用于全部注意力层；臂看不出它在完整退火里的效果 |
| R1 | 接力：AUTO_SHUTDOWN | 事实：脚本只在注释里写了 "No AUTO_SHUTDOWN"，没有清掉这个变量；run_train.sh 在 STATUS 不是 3 或 4 时，见到 AUTO_SHUTDOWN=1 就关机。打桩模拟：从带 AUTO_SHUTDOWN=1 的 shell 启动，臂的 run_train.sh 收到了 AUTO_SHUTDOWN=1。推断：实机上第一臂结束就关机，退火不会开始；README:42 和 a800x2_anneal.yaml:4 还留着带 AUTO_SHUTDOWN=1 的命令，复制粘贴时可能带进来 | relay:4-5；run_train.sh(v3.1):43；/tmp/rt1415/sim/r2/trace.txt | 属实 | 中（概率低，后果大），启动前必须改 | 开头加 export AUTO_SHUTDOWN=0，并写进 started 状态 |
| R2 | 接力：pgrep 子串匹配 | 事实：pgrep -f 对所有进程的命令行做子串匹配。我的部署模拟第一次就被闸门拦下，原因是外层 shell 的命令行里含 "run_train.sh" 字样。写成 bash -c 'while pgrep -f "lm05b.train" …' 的等待循环会匹配到自己，5 秒后仍在等（exit 124）；它活着期间，接力的 pgrep 也会匹配到它。推断：实例上任何命令行含这些字样的常驻命令（智能体写的"等阶段 1 结束再跑"循环、watch、tail -f scripts/run_train.sh）都会让接力一直停在 waiting，或让 deploy_v31.sh 拒绝、接力停在部署 | relay:37-39；deploy_v31.sh:9-11；/tmp/rt1415/pgrep_demo2.sh | 机制属实；实例上是否会出现存疑 | 中 | 接力启动时记下 launch_stage1_v3.sh 的 PID，用 kill -0 等这个 PID；部署闸门改用"nvidia-smi --query-compute-apps 为空"加锚定模式；登记一条规则：智能体不要留下命令行含这些字样的常驻命令 |
| R3 | 接力：一臂失败就全停 | 事实：任何一臂的日志里没有 "[run] exit status 0" 就整个停下；而登记的规则 3 和 ab_decide.py 都能处理缺臂（A 缺就用 A；B 或 C 缺就在剩下的臂里选）。推断：臂在夜里跑（约 22:45–04:00），停下后 GPU 一直空等到下一次检查（按 11:15 第 7 条约 4 小时） | relay:67；design:27；ab_decide.py:41-43 | 不一致属实；空等时长存疑 | 中 | B 或 C 失败：记录、跳过，继续做决定；A 失败：按规则 3 用 A 跑完整退火，它也失败才停。另外在 23:00、00:45、04:15 左右各排一次检查 |
| R4 | 接力：闸门都在阶段 1 结束后才跑 | 事实：CPU 测试、三臂数据闸门、配置文件比对都在等待循环之后。推断：实例环境的问题（依赖版本、meta 缺失、文件冲突）要到约 22:40 才暴露，那时 GPU 只能空等 | relay:36-58 | 属实 | 中 | 启动时先做预检：把 lm05b 复制到临时目录、叠上 patch_v31/tree、以 nice 19 跑这 8 个测试；跑三臂数据闸门；做配置比对；确认部署脚本存在。然后再进等待循环，阶段 1 结束后照旧再做一遍 |
| R5 | 接力：不能重跑 | 事实：如果 runs/a800x2_ab_X 已经存在且 optim.pt 已被删，train.py 直接拒绝（"has checkpoints but none with optim.pt"），重试一次后接力停。如果 runs/a800x2_anneal 里有可续的旧检查点，会接着续训，而不是从 22889 分叉（run 目录里的检查点优先于 init_from）。旧的 ab_X_dedup.json 不会被删，本次打分失败时会沿用旧值 | train.py:221-226；relay:68-73 | 读代码属实 | 中 | 每个 run 启动前检查目录：已有最终评测的臂跳过，其余目录已存在就停下并说明原因；打分前先 rm -f ab_X_dedup.json |
| R6 | 接力和 ab_decide：去副本分数接口 | 事实：接力把脚本的 stdout 写成 JSON 文件；LM.hidden 第一次前向会往 stdout 打印 "[model] attention backend …"。"日志行加 JSON"的输入让 ab_decide 抛 JSONDecodeError，内容是裸数字时抛 AttributeError，接力都会停在决定这一步。另外三点：没有超时；按脚本路径运行时 sys.path[0] 是 relay 目录而不是 $C；接力在每臂结束时才看脚本在不在，脚本中途才放进来就只覆盖部分臂，随后所有臂退回用 en_web | relay:69-73；model.py:177-180；ab_decide.py:45-48；/tmp/rt1415/abtest 例 6、7 | 属实 | 中，启动前必须改 | 脚本把 JSON 写到参数指定的路径；接力加 timeout，并挪到第 4 阶段对所有臂统一打分；ab_decide 读不出就当缺失并标记；脚本自己把 /root/autodl-tmp/lm05b 加进 sys.path，并用 GPU 跑 |
| R7 | ab_decide：非有限值 | 事实：A 的某个领域为 NaN 时没有候选，于是选 A，等于把坏掉的臂选中（例 3）。A 的去副本值为 NaN 且排在第一时，best 变成 NaN，tied 为空，抛 IndexError（例 4）。inf 会被正确排除（例 8） | ab_decide.py:51-61 | 属实 | 中 | 先检查 isfinite；不合法的臂按"无结果"处理；A 没有合法结果时标记并停下等人，而不是自动跑 24 小时 |
| R8 | 接力：运行环境 | 事实：只 source 了 venv 的 activate，没有 source /root/autodl-tmp/lm05b_env.sh（其中设 TRITON_CACHE_DIR、TORCHINDUCTOR_CACHE_DIR、HF_HOME、PYTHONPATH、TOKENIZERS_PARALLELISM），也没设 TMPDIR（08:41 第 2 项要求放到数据盘）。推断：如果启动接力的 shell 里没有这些变量，编译缓存会写到只剩 3.8 GB 的系统盘，而且要冷启动编译 | relay:33；scripts/env_setup.sh:12-20 | 读代码属实；实例 shell 环境存疑 | 低 | 改为 source lm05b_env.sh；export TMPDIR=/root/autodl-tmp/tmp |
| R9 | 接力：allow_config_change | 事实：ZLOSS 与 "1e-4" 做的是字符串比较，不同就加 allow_config_change=true；这会放行任何模型配置变化，只打印不拦。写成 0.0001 也会触发 | relay:25-26；train.py:230-237 | 属实 | 低 | 改成数值比较；启动后 grep 训练日志里的变化清单，除 train.z_loss 外有任何一行就停 |
| R10 | 接力：设置冻结的时点 | 事实：relay.env 只在启动时 source 一次。推断：如果接力在 22:35 之前就启动，基于 22000 或 22889 检查点得出的 0.95 预案或 QK 采纳线结论进不了这次退火 | relay:13 | 属实 | 低 | 在 decisions.md 写明冻结时点；或在等待循环之后重读 relay.env，并写进 relay_status.json（臂和退火仍用同一个值） |
| R11 | 臂的训练配置 | 事实：eval、diag、ckpt 的间隔都是 400；23200%400=0 而 23289%400≠0。所以 23200 会多一次标准评测（约 1.5 分钟）和一个 4.5 GB 的检查点（随后被删）；诊断和第 0 层探针只在 23200 记，终点不记。设计文本写的是"结束时做一次标准验证" | a800x2_anneal_ab.yaml:23-26；train.py:388、394、424；design:19 | 属实 | 低 | eval_interval 和 ckpt_interval 设成 100000（终点照样评测和存盘），diag_interval 设成 23289；或者接受现状，改设计文字 |
| R12 | 文档残留 | 事实：代码 README:42 仍是 "AUTO_SHUTDOWN=1 … main_hybrid.yaml"（没有补丁，也没有 z-loss），a800x2_anneal.yaml:4 仍带 AUTO_SHUTDOWN=1。03:10 第 (8) 条说这两处随 v3 部署一起改，但 v3 和 v3.1 都没包含 | README.md:42；configs/train/a800x2_anneal.yaml:4；decisions.md:149 | 属实 | 低 | 并入 v3.1 部署（只改注释和文档），或单独登记 |
| D1 | A/B：C 可被选中 | 事实：TIE_ORDER 里有 C。C 能凭 E 最低胜出（例 2）；也能在 E 比 A 差 0.003 时，凭 M5 低 0.005 把 A、B 挤出候选而胜出（例 10）。五个验证集是阶段 1 各源的留出切分；A/B 的中文、代码切片与阶段 1 的源没有共同输入文件，code_anneal 是 OpenCoder 的合成和算法语料。check_data 只算本阶段：C 跑完整退火时，英文源累计约 2.05+0.52=2.57 遍。推断：BPB 结构性地偏向"接着读阶段 1 的分布"；高质量退火想要的下游收益，BPB 看不到；C 胜出就等于不做高质量退火，而接力随后会自动跑 24 小时 | ab_decide.py:21、52-61；/tmp/rt1415/abtest 例 2、10；configs/data/anneal_mix.yaml 的 val 段；decisions.md:120；redteam/rt_plan_goal.md:147；check_data.py:31-40 | 规则行为属实；"偏向 C"为推断 | 高，启动前必须定 | 把 C 改成只记录的对照：候选和 min(M5) 只在 A、B 之间算。若要保留 C 可选，先请用户同意"可能不做 HQ 退火"，并且 C 胜出时停下等人 |
| D2 | A/B：测不到重复 | 事实：400 步里 A 读到英文 HQ 切片的 12.7%（0.30×0.419B/0.992B），B 读到 7.0%，没有任何文档被读第二次。所以 B 对 A 只是"英文少一半"，只能靠不超过 0.002 的平手偏好胜出。设计表里的"读几遍"只算了退火：英文 HQ 的 9 个输入文件里有 7 个与 fineweb_edu 同源，阶段 1 已读约 2.05 遍，累计约 A 3.9 遍、B 3.05 遍 | design:9、12-16；decisions.md:120；reports/2026-12-28_0200.md:221 | 属实 | 高（它要回答的问题没被回答） | 3 臂内更干净的方案是 A、A_rep、B。A_rep 与 A 配比相同，只把英文 HQ 换成同目录下只列 1 个左右分片的 meta 子集文件，使 400 步内读约 1.3–2 遍；子集 meta 里要去掉或改正 train_tokens（check_data.py:20-28 会优先读它），闸门按臂预算 4.2e8 算。规则：E(A_rep)−E(A) 不超过平手线就用 A，否则在满足 M5 和领域线时用 B。A_rep 的唯一数据更少，会高估重复的害处，所以"没差别"是强证据，"有差别"只是弱证据。如果不改设计，就在登记文本里写明本 A/B 不检验重复 |
| D3 | A/B：阈值与 E 的作用 | 事实：没有重复臂或换种子臂，0.002、0.003、0.010 三个阈值都没有噪声估计。评测范围内 201/3,769 篇英文验证文档有副本，占 4.40% 的 token。推断：400 步内各臂重读这些副本的份额很小，E 与 val/en_web/bpb 之差大约在 1e-4 量级，退回 en_web 带来的污染偏差约不超过 0.0005。所以 E 对这次决定几乎不起区分作用，它的价值在最终报告 | decisions.md:147；design:22、28 | 存疑（量级为估算） | 中 | 报告所有差值；决定落在任一阈值 ±0.001 以内时标"接近线"；如果需要可信的平手线，加一个 A 的换种子臂（约 1.75 小时） |
| D4 | A/B：规则只优化英文 | 事实：主指标 E 只看英文；其他领域只受 M5 +0.003 和单领域 +0.010 两条线约束。例 9：B 英文差 0.0099、其余四个领域各好 0.02 时选 B（A 被 M5 线挤出）。推断：这与"8 个完形任务全是英文"的主判据一致 | ab_decide.py:52-53；decisions.md:149 | 属实 | 信息 | 在设计里写明这一取舍即可 |
| C1 | 转换：独立前向并不独立 | 事实：olmo_ref 与转换共用全部语义假设：q/k/v 顺序、up/gate 顺序、rotate-half、eps、无 QK-norm。所以 logits 逐位一致只证明改名和拆分没写错。语义错误只能靠真实文本 NLL 是否合理、以及 up/gate 互换的反向对照来发现；RoPE 约定和 q/k/v 顺序没有反向对照；所有检查都只打印、不判定 | check_1415_ddconv.py:96-123、160-171 | 属实 | 中 | 在同样 4 篇文档上加三个变体：交错式 RoPE（在每个头内把 q、k 的行按 (i, i+hd/2) 交错重排）、q↔k 或 k↔v 互换、eps=1e-5。正确映射应明显好于前两个，与 eps 变体几乎相同。检查改成断言：logits 相对差小于 1e-4、因果性差为 0、严格加载通过 |
| C2 | 转换：BPB 口径 | 事实：两边用同一段文本、同一个字节数，并各以边界符开头（我们是 sep，对方是 EOS），口径基本公平。几处偏差：截断点在我们分词器的第 1024 个 token，对方可能在末尾切开一个词；对方 2048 的截断没有检查；文本是经我们 NFC 规范化后的；"干净"文档只是相对我们的训练数据而言，DataDecide 训在 FineWeb-Edu 上，部分文档可能在它的训练集里；默认的 32 篇是与副本文档按长度配对的样本；脚本依赖 did201.json 里有 '14000' 这个键。推断：截断偏差约不超过 0.001 BPB，对 DataDecide 不利；训练集重合对它有利，大小未知；32 篇均值的标准误约 0.01–0.03 | check_1415_ddconv.py:128-152 | 事实属实；偏差大小存疑 | 低 | 截断改在空白处，或只取完整的短文档；断言 x.shape[1]≤2048 并报告截断篇数；结果只作健全性检查，不作比较；真要比较时，另查与 DataDecide 训练集的重合，或在报告里注明 |

## 三、核对通过的部分

### v3.1 对训练的影响（属实，实测）

- **数值完全不变**：
  - 单进程：同一配置下 v3 和 v3.1 各训 12 步（v3.1 每步算按源 loss、每 4 步跑探针，z-loss 1e-4，下限 20）。第 6、12 步的 model.pt 和 optim.pt 共 132 个张量逐位相同，每步的 train/loss 和 grad_norm 也相同。
  - 2 rank gloo DDP（按源每 2 步）：第 12 步模型逐位相同；按源 token 合计 1024，等于全局批。
  - 注入异常：在 rank 1 的第 5 次训练态 token_nll（第 4 步）注入异常。两个 rank 都关掉了按源统计，跑完全程，模型仍与 v3 逐位相同，没有挂起。
- **torch.compile**：用一个 24 层 GGGA 的小模型，在 CPU 上用计数后端，按"训练→按源→评测（含短批）→训练→诊断→训练"的顺序跑。
  - v3 和 v3.1 两种顺序下，Block.forward（model.py:37）都是 6 个缓存条目：G 和 A 各有"有梯度静态、无梯度静态、无梯度动态批"三种。v3.1 不新增条目。
  - train/eval 模式不在守卫里，所以按源前向和 evaluate_bpb 共用同一组无梯度图。
  - 诊断仍是 eager，诊断之后训练不重编译。
  - 上限是 8；torch 2.8 超限时走 RUN_ONLY（convert_frame.py:1347-1350），已有的图照用，训练不会退回 eager。
- **显存和开销（读代码）**：
  - 按源前向走的就是 evaluate_bpb 用的 token_nll，形状同样是 [8, 4096]，autocast 也一样，阶段 1 每次评测都跑过这条路径。
  - 它在上一个微批的激活释放之后、下一个训练前向之前运行，DDP 梯度桶本来就常驻，所以峰值不变（可以用 perf/max_mem_gb 验证）。
  - 开销：每 100 步多 16 个微批的无梯度前向，约 1/3 步，即约 0.33%。
  - 探针诊断是 rank 0 上 [5, 1024] 的 eager 前向，logits 约占 1.3 GB 临时显存。
- **DDP**：按源前向在未包装的 model 上运行，不经过 DDP，没有集合通信。src_now 在各 rank 上由相同的 step、interval、src_on 算出。出错标志经 all_reduce 后，各 rank 一致地关掉统计。
- **数据加载确定性**：Batch.sources 来自已有的 my_slots，不用随机数，预取线程和 state_after 都没变。逐位一致的结果也证实了这点；测试用例逐行核对了来源标签。
- **探针里的 g**：就是送进 gdn_core 的、过了下限之后的 g——测试 monkeypatch gdn_core 抓到的 g 与份额逐项相等。按 [B,T,HV] 对前两维求均值，得到 16 个头；GGGA 的第 0 层是 G。
- **QK 衰减**：主模型只选中 12 个张量（blocks.{3,7,11,15,19,23}.mixer.{q,k}_norm.weight），都在 "norm" 组。学习率换算正确，不动优化器的 param group 和状态，检查点结构不变。
- **deploy_v31.sh**：
  - 9 个文件在 acap、v3、v3.1、tree 中的哈希与脚本里的表一致。
  - patch_v31.diff 能干净地打到 v3 上并得到 v3.1。
  - 模拟结果：
    - 从运行中代码部署：部署 9 个文件，orig 里的 8 个与原文件相同。
    - 重跑：全部 "already"。
    - 从 v3 部署：部署 5 个，另 4 个已是 v3.1。
    - 混合版本：能补齐。
    - 改过的代码文件或改过的 tree 文件：都拒绝，且不动任何文件。
    - 可执行位：保留。
- **测试**：v3.1 全套 115 passed、12 skipped（97 秒）；v3 全套 110 passed、12 skipped；接力跑的 8 个测试 89 秒全过。

### 接力脚本（属实，打桩模拟加读代码）

- **控制流**：
  - 在模拟根目录里（用桩替代 python、run_train.sh 和部署脚本），从 started 到 done 全部走通。
  - 臂的命令是 `run_train.sh main_hybrid_acap.yaml a800x2_anneal_ab.yaml <data> --set run_name=a800x2_ab_X z_loss=1e-4`，MAX_RETRIES=1；退火是 `… a800x2_anneal.yaml <data> --set z_loss=1e-4`，用默认的 2 次重试。
  - 只删 runs/a800x2_ab_X 下的 optim.pt；relay_status.json 是原子写入。
- **bash 细节**：
  - SETS 至少有一个元素，"${SETS[@]}" 在 set -u 下安全。
  - fail 都在主 shell 的 `||` 里调用。
  - venv 的 activate 在 set -u 下可用（py3.13 的 venv 实测）。
  - flock -n 能防止双开。
- **"正常结束"的判断**：
  - 旧 run_train.sh 写 "[run] exit status N"，v3 写 "[run] exit status N (outcome)"；'^\[run\] exit status 0' 两种都能匹配，而且只在成功时出现。
  - launcher 在 keep_ckpt 之后才退出，所以等它退出再查 KEEP、optim.pt、DONE 是对的。
  - 崩溃重试的 30 秒间隔里 launcher 仍在，不会误判。
- **步数**：
  - 分支时 stage_start=22889，臂的 total=22889+400=23289，终点必定存盘和评测。
  - 完整退火 5,723 步，到 28,612。
  - avg_ckpt --last 4 取 27500、28000、28500、28612。
- **z-loss 来源**：
  - 22889 的 meta 由运行中的旧代码写，没有 train_config，所以回落到 runs/a800x2_s1/config.json（12-27 08:05 那次启动，值为 1e-4）。
  - 用 v3.1 的 config_changes 干跑：臂和退火的配置在 z_loss=1e-4 时无变化；1e-5 时只列出 train.z_loss；不带 --set z_loss 会被拒。
- **磁盘（按保留规则推算）**：
  - 阶段 1 末约剩 32 GB（15000、20000 两个里程碑约增加 4 GB）。
  - 三臂各留 2.1 GB，每臂运行时临时多占 9 GB。
  - 退火稳态占 10.8 GB，存盘瞬间 15.3 GB。
  - 全部结束约剩 8 GB；MIN_FREE_GB=15 的两处检查都能通过。
- **数据**：
  - 闸门数字与简报一致：A 为 1.81/0.92/0.87/1.48/0.34，B 为 1.00/1.00/1.00/1.48/0.59，C 为 0.52/0.30/0.47/0.22/0.14。
  - wiki 在三份配置里都在下标 4、名字相同，所以会接着阶段 1 的游标和同一个置换读（loader.py:57-62、94-100、118）。
- **是否越出用户批准**：除了 R1（没有强制）和 D1（C 可选）之外，没有越出 08:41 的批准。
  - 不导出，不跑基准评测。
  - 不删 22889 或 22000。
  - 默认 z-loss 1e-4，QK 衰减默认关。
  - v3.1 的部署以本次审查通过为前提（08:41 的工作计划写的是 "v3 (or v3.1 if reviewed)"）。
  - 臂和退火的 run 名都匹配 wandb_pack_loop.sh 的 'a800x2_*'，会进 wandb 离线打包；这个打包循环是否还在实例上运行，我无法确认。

### 转换（属实，读代码加小检查点实测）

- **映射与 OLMo-1 的 OLMoSequentialBlock 一致**：
  - att_proj 按 fused_dims 拆成 q、k、v。
  - ff_proj 用 chunk(2) 切开，前半是 x（up），后半是 gate，SwiGLU = silu(gate)·x，与 HF 的 OLMo 转换脚本一致。
  - RMSNorm 是 weight·x̂（不是 1+w），eps 取自 config；早期 OLMo 版本固定用 1e-5，差别可忽略。
  - RoPE 是 rotate-half，作用于整个 head_dim=84，theta 10000。
  - ff_out 不共享。
  - 50304 行全部保留，训练时 softmax 就是 50304 维。
  - 以上 OLMo 源码细节凭我对代码的了解，没能联网复核。
- **随机小 hf_olmo 检查点**（2 层、d=64、embedding 128 行、vocab 120），在 transformers 5.27.1 下：严格加载通过，inv_freq 一致，与独立前向的 logits 最大差 0.0，因果性差 0.0。
- **内存**：按 dim 0 拆出的是连续视图，不复制。T（fp32 约 2.39 GB）加 Llama 模型（约 2.39 GB），峰值约 5 GB。
- **耗时（估算）**：约 1.2 GFLOP/token × 约 1,100 token × 36 篇 ≈ 50 TFLOP，3 线程约 5–15 分钟。

## 四、建议在部署/启动前登记或修改的事项

**必须做（启动接力前）：**
1. relay_after_stage1.sh 开头加 `export AUTO_SHUTDOWN=0`（R1）。
2. 决定 C 的地位并登记（D1）。推荐 C 只记录、不参选：ab_decide 的候选、min(M5) 和 TIE_ORDER 都只含 A、B。如果保留 C 可选，需要用户明确同意，而且 C 胜出时停下等人。
3. 改去副本分数的接口和 ab_decide 的健壮性（R6、R7）：
   - 脚本把 JSON 写到参数指定的文件。
   - 接力在第 4 阶段统一打分，并加 timeout。
   - ab_decide 遇到读不出的文件或非有限值，按"无结果"处理并标记；A 没有合法结果时停下。

**应该做（建议同一次改完）：**

4. 等待阶段 1 改成按 launcher 的 PID 等；部署闸门改用 nvidia-smi 的进程表加锚定模式；登记一条规则：智能体不要留下命令行含 lm05b.train、run_train.sh 或 launch_stage1_v3.sh 的常驻命令（R2）。
5. 预检前移到接力启动时：测试在临时副本上跑，三臂闸门和配置比对也提前做（R4）。
6. 臂失败的处理改成与规则 3 一致，并按各阶段的预计结束时间排检查（R3）。
7. 加可重跑保护（R5）；改用 source lm05b_env.sh，并设 TMPDIR（R8）。
8. 在 A/B 设计里写明三点，或者改成 A_rep 设计（替换 C），在第一臂之前登记（D2）：
   - 400 步臂不检验重复（A 读 12.7%，B 读 7.0%），B 只能靠平手胜出。
   - "读几遍"改成累计：HQ 英文 A 约 3.9 遍、B 约 3.05 遍；C 的英文源 2.57 遍。
   - 如果想保持英文份额不变，可以把 0.135 给阶段 1 的 fineweb_edu（这里叫 B′）：名字用 en_web_edu，并放在下标 0，才能接着阶段 1 的置换读。但 B′ 会带来和 C 一样的分布偏向。
9. 登记 l0gate 探针的口径（不对 0.95 线）；或改成在进程内按词表算的、精确的频率加权份额（P1、P2）。

**可选：**

10. 调整臂配置的 eval、ckpt、diag 间隔（R11）。
11. allow_config_change 只放行 z_loss（R9）。
12. 登记 relay.env 的冻结时点（R10）。
13. deploy 改成两阶段替换，并改失败信息（P4）。
14. 补测试（P5）。
15. 改 README:42 和 a800x2_anneal.yaml:4 的残留命令（R12）。
16. 如果启用 QK 衰减，按 Σscale 的公式定 wd 值（P6）。
17. 转换脚本：加 RoPE 约定和 q/k/v 顺序的反向对照，把打印改成断言，检查 2048 截断（C1、C2）。

**对目标的再审视**（按用户的长期要求）：
- 最终目标要靠退火段把 HQ 数据的收益带进模型，再在英文完形上与参照模型比较。
- 当前 A/B 的指标是阶段 1 分布上的验证 BPB：
  - 它看不到 HQ 退火要带来的下游收益。
  - 它结构性地偏向"接着读阶段 1"。
  - 400 步也测不到重复。
- 照现在的设计跑，最可能的结果是：A 与 B 的差主要反映英文份额，而 C 有相当的机会被选中。
- 做完 D1 和 D2 的改动后，A/B 就变成"HQ 配比的护栏，加上对重复问题的直接检验"，与目标一致。
- 再进一步的改进需要用户先定完形口径 (a)/(b)/(c)（07:05 第 (7) 条）：
  - 如果口径能在 12-29 22:35 前定下，就可以在三臂终点各跑一小组英文完形（用官方 CLI，每臂约 20 分钟），让配比决定直接对上主判据。
  - 否则维持只用 BPB，并在报告里写明退火配比的选择依据有限。

**来自记忆的内容**：只用了两条用户偏好——"每次给改进建议、复核方案能否达到目标"和"训练要能在 wandb 上看"，分别体现在上面这段和第三部分讲 wandb 的那一句。没有需要新记住的用户信息。

我写的实验脚本和副本都在容器的 /tmp/rt1415/：
- exp/：v3 与 v3.1 的逐位比较、gloo DDP 加注入、Dynamo 计数。
- sim/：接力打桩。
- dsim_cases.sh：部署模拟。
- abtest/：ab_decide 用例。
- ddconv/：转换小检查点。
- pgrep_demo2.sh：pgrep 自匹配演示。