# 红队复核记录：2026-12-30 04:30 检查（lm05b）

- 日期：2026-12-30
- 复核人：独立红队子智能体（只读）。我没有参与这次检查，也没有参与派生脚本的编写。
- 复核时间：容器里约 05:19–05:42（阅读、重算、重跑测试）。**读实例两段：05:24:17–05:27:11 和 05:36:13**（实例本地时间，Asia/Singapore，UTC+8，以服务器响应头的 Date 为准）。第一段约 75 次 contents API 的 GET：给 50 个文件算哈希（在浏览器页面里算，内容没有出浏览器），读 ab_decision.json、ab_outcomes.json、relay_status.json、relay.log、anneal.log、ab_A_rep.log、两个 config.json、退火和三个臂的 metrics.jsonl、阶段 1 的 metrics.jsonl（只取第 22000、22889 步的评测）、gpu_read1_0430.txt、wandb_pack.log，列了 lm05b_agents、runs/a800x2_anneal、它的 ckpt 和 step_00023000、runs/a800x2_s1/ckpt 五个目录。第二段 8 次 GET（Date 都是同一秒）：读 22:40 的六个输出（floor2_2240.log、ckpt_2240.log、qkchan2_2240.log、ext_2240.log、sink20_2240.json、logitsplit_2240.json），在浏览器里用小表脚本的同一组正则试解析。**下次分窗统计吞吐时，这两段都要排除**（第二段只有约 1 秒，落在一条 10 步记录里）。
- 复核对象（都在容器 /home/claude/sync/s0430/，复核前后哈希不变，见文末）：
  - 报告草稿 report_draft.md、决定条目 entry_0430.md、决定单草稿 decision_0430_draft.md、下一次提醒草稿 next_check_0835_draft.txt；
  - 派生脚本 derive/：mk_anneal.py、test_derive.py、test_derive.log、MANIFEST.txt、NOTES.md 和 out/ 的 28 个文件（还没运行，实例上还没有任何 a24000 文件）。
- 规则依据：
  - decisions.md（72288ba537c27c21，容器上传包和实例一致），尤其 12-30 00:55 第 (1)、(4) 条（退火期间的测量计划）和 02:45 第 (1)、(2)、(3) 条（退火验证的判法、外推、这次检查的内容）；
  - 12-28 16:00 登记的 A/B 规则（relay_v2/ab_decide_v2.py 48e4cf7e25c12a1b，容器和实例一致）和设计 relay_v2/anneal_ab_design_1820.md；三个臂的配置 anneal_mix.yaml、anneal_ab_B.yaml、anneal_ab_Arep.yaml；
  - 提醒原文 /home/claude/sync/s0140/next_check_0430_sent.txt；上一次报告 reports/2026-12-30_0140.md 和红队记录 redteam/rt_check_0140.md。
- 做法：
  - 报告、条目、决定单里的数，逐个从实例的原始文件重算：A/B 规则（第 23289 步评测、三个 dedup 的 E、7 个输入哈希）、32 篇和 201 篇的外推、第 23000 步的验证和与第 22889 步的差、lr/scale 的 1-sqrt、训练记录、第 0 层占比、检查点、吞吐分窗（逐条按报告的口径重算，Mann-Whitney 用 scipy）、磁盘算式、wandb、GPU 读数；
  - 派生脚本：在 /tmp/rt0430 重跑 test_derive.py（10 组全过，输出和 test_derive.log 逐字相同）；自己用 mk_anneal.py --N 24000 派生一遍，28 个文件和 out/ 逐字节相同；23 个派生文件逐个和来源 diff；查了每个脚本对检查点路径的全部用法、全部由 Python 写的输出、链和启动脚本的全文、小表脚本的判定逻辑；25 个来源和 3 条 22:40 链在容器和实例上的哈希都等于 mk_anneal.py 里钉死的值；启动脚本要核的 v3.1 四个文件的哈希在实例上对得上，它要的 22:40 输入都在；
  - 我没有写实例上的任何文件，没有用终端，没有起进程，没有碰 GPU，没有读检查点；没有调用 sh2 和 put，也没有覆盖 sh2、put、getf、JT；新定义的全局函数和变量都以 rt_ 开头。容器里的计算都在 /tmp/rt0430、用 nice 19。

## 结论：阻断 1 条，重要 1 条，次要 12 条

所有数都从原始输出复现了，A/B 决定按登记规则执行无误、退火的配置和学习率都对；但报告和决定单把 A_rep 当成“A 的配比再跑一次”，这是错的（A_rep 是登记的重复探针），由此得出的“两次训练之间的差”“B 落在 A 两次之间的波动里”和要登记的“教训”都要改，改好才能发；派生脚本整体可用，但小表脚本会把 22889→23000 这段的 ×9.01 涨幅写进单头线、带到以后各次检查，和这次的决定不符，要先改脚本、重派生、重核哈希再放到实例上。判法里“此前”只算退火自己的评测，是原文的自然读法。

## 逐项核对

### 1. A_rep 和 A/B 决定

- A_rep 臂：ab_A_rep.log 95 行，没有 Traceback 和非有限值（只有 TF32、wandb 离线、PYTORCH_CUDA_ALLOC_CONF 的提示），最后两行 “[run] exit status 0 (finished)” 和 [pack] wandb_offline_20261230_034510.tar.gz；relay.log 03:45:19 finished、03:46:12 decided。第 23289 步五领域 0.83508、1.02905、0.93754、0.73214、1.12019，平均 0.93080；E 0.812049；32 篇 0.844069。与报告一致。
- 决定：我用三个臂第 23289 步的评测和三个 dedup 的 E 重算：E(A_rep) − E(A) = +0.003849 > 0.002；M5：A 0.928588、B 0.928428、A_rep 0.930798，M5(B) − min(M5(A), M5(B)) = 0 ≤ 0.003；B − A 各领域 +0.00356、−0.00104、+0.00178、+0.00116、−0.00626，最大 +0.00356 ≤ 0.010。所以按规则 3 选 B，与 ab_decision.json（a8fb36ce0760775f）的 choice B、evidence weak、flags 和 near_line 都空一致。它记下的 7 个输入哈希（三个 metrics.jsonl、三个 dedup、s1_22889_dedup）和实例上的文件逐个相同。
- 评测抽样标准误：ab_decision.json 里 E(A_rep) − E(A) 按 3,562 篇是 0.000150，E(B) − E(A) 是 0.000069。“不是评测噪声”这半句成立。
- **“A_rep 是 A 的配比再跑一次”不成立**（阻断 1）：A_rep 的配置、规则文档串、设计、relay_status.json 的 rep_subset 和 decisions.md 都写明它是重复探针，英文 HQ 源换成了约 78.6M token 的子集。所以“两次训练之间的差（数据顺序不同）”“同一配比重跑一次就差 0.0038”“B 落在 A 两次之间的波动里”“A 的两次平均”“A 外推 0.28% 和 0.69%、平均 0.49%”都站不住，见发现。
- B 支外推：0.8276 × (1 − 0.013536) = 0.81640，比 DataDecide-300M 的 0.8117 高 0.0047（0.58%），是阶段 1 差距标准误 0.0023 的 2.0 倍（按括号里的 0.0022 是 2.1 倍）；A 支 0.28%。数复现了；“偏保守”的说法对 B 的英文要加限定（次要 5）。

### 2. 退火的开头

- 配置：runs/a800x2_anneal/config.json：init_from runs/a800x2_s1/ckpt/step_00022889，reset_optimizer false，seed 1234，6B token，每步 1,048,576 token，lr 4e-3，warmup 0，decay_type 1-sqrt，decay_start 22889，decay_steps 5,723，min_lr_ratio 0，eval_interval 和 ckpt_interval 500，keep_last_ckpts 4，ckpt_keep_optim 1，diag_interval 1000，z_loss 1e-4。配比 en_web_edu_hq 0.165（fineweb_edu_score4）、zh 0.24、code_hq 0.23（code_anneal）、math 0.16、wiki 0.205，等于 anneal_ab_B.yaml（0a5db72f26513ddb）。实例上 configs/train/a800x2_anneal.yaml 是 c8ba592c3156aaba（与登记一致），main_hybrid_acap.yaml 1e63f4665e46eb70。阶段 1 的配比（runs/a800x2_s1/config.json）：en 0.55（fineweb_edu）、zh 0.15、code 0.15（code），与报告一致。
- anneal.log：现在 58 行（04:30 时 36 行），只有 TF32 和 wandb 离线的提示，没有 Traceback 和非有限值；“config check: same model config and z_loss 0.0001 … as step_00022889”“branched from … step_00022889 at step 22889”；wandb run 4rr19ewx（离线）。Muon 动量从第 22890 步起就是 0.95，没有重新热身。
- 学习率：1 − sqrt((s − 22889)/5723) 在 22890、23000、23060 是 0.98678、0.86073、0.82714，与记录逐位相同；23500 0.67326、24000 0.55940、25000 0.39266、28000 0.05498，提醒和决定单里的 0.673、0.559 对。
- 第 23000 步验证（04:15:26）：0.855921、1.054308、0.955032、0.754499、1.147810，平均 0.953514；第 22889 步 0.847543、1.056539、0.933911、0.754200、1.167532，平均 0.951945；差 +0.00838、−0.00223、+0.02112、+0.00030、−0.01972，平均 +0.00157。两个例外（非有限值、高于 0.01）都没出现，只记录、不报警，这个判断对。
- 第 0 层占比：trainer 的 l0gate/L00_G/floor_share 在第 23000 步 0.97617、0.71152、0.80488、0.85625、0.82617，报告的 0.976、0.712、0.805、0.856、0.826 对（同一条诊断里 diag/L00_G 那组是另一个探针，h4 只有 0.659，别混用）。第 0 层 head 0 的 A 645.65、at cap 1 对。
- 检查点：ckpt/ 下只有 step_00023000（model.pt 2,109,983,443、optim.pt 2,385,648,139、meta.json 3,371、DONE，DONE 04:15:29）。
- 训练记录：loss、按源 loss、显存、MFU 都对；梯度、logz、ZClip、吞吐的范围写得不准（次要 3）。
- 对第 23000 步变化的解释：大体站得住，两处收一收（次要 4）。

### 3. 判法的澄清（报告第 6 节、决定单第 (1) 条）

- 是原文的自然读法。02:45 第 (1) 条先列出退火的评测（“the anneal evaluates at 23000, 23500, …, 28500 and 28612”），再说从第 23500 步起每次和上一次比；“lowest earlier eval”和“previous eval”是同一串评测里的说法；第 22889 步只以“22889's 0.95194”出现在第 23000 步的例外里，而那个例外允许第 23000 步比第 22889 步高到 0.01。若把第 22889 步算进“此前”，第 23500 步只要比第 22889 步高 0.0016 就报警，比第 23000 步自己的容许严得多，和判法给第 23000 步单列例外的安排不合；注释“against a sawtooth rise”说的也是退火这一串评测里的锯齿。
- 挑结果之嫌低，但要写清楚：两种读法只在第 23000 步高于第 22889 步时才不同，而这次正是这种情况，所以“看到之后才写”这一点必须留着（草稿留了）。两种读法的差别只落在第 23500 步介于 0.95354 和 0.95511 之间的情形；那时它已经比第 23000 步高，照判法“记一笔、下次再看”，若第 24000 步再升就是“连续两次”报警。也就是说这条读法只决定这种小幅上升是报警还是记一笔，不会让真的变差漏过去；退火末的平均还要低于 B 臂的 0.92843 这一条也在。
- 漏了一处：“连续两次都升”同样要写明从第 23500 步算起（第 23000 步比第 22889 步高不算一次“升”），否则下次有人会把 22889→23000 的 +0.00157 当作第一次“升”，第 23500 步只要比第 23000 步高一点就报警（次要 1）。建议写法见文末。

### 4. 吞吐分窗（第 4 节）和磁盘（第 5 节）

- 吞吐：按报告的口径（从第 22920 步起，23010、23110、23210 单列，一条记录对应它和上一条之间的 10 步，与时段有重叠就算进去）逐条重算，表里每个数都对：B 安静 30 条中位 71,614；22:40 红队 2 条 71,555（−59，p 0.33）；01:40 红队第一段 2 条 71,646.5（+32，p 0.61）；低值 69,129–69,307，中位 69,185；A_rep 安静 25 条 71,558；dd201 链 3 条 71,496（−62，p 0.17）；红队第二段 2 条 71,491（−67，p 0.18）；01:40 检查最后的读取 4 条 71,616（+58，p 0.03）；低值 69,066–69,131。两臂口径有一处不一（次要 7）。
- 磁盘：算式对：4 × 2,109,983,443 + 2,385,648,139 = 10,825,581,911 B = 10.08 GiB，19,162,636,288 − 10,825,581,911 = 8,337,054,377 B ≈ 7.76 GiB。df 本身我没法用 GET 核，只核了检查点大小。建议补上和接力停机线的比较（次要 8）。
- wandb：wandb_pack.log 03:58:26 lm05b 7 个 run，04:28:27 lm05b 7 个 run（6.9M）、ablations 10 个 run（3.5M），与报告一致；之后 04:58:28 又打了一包，还是 7 个 run。
- GPU：gpu_read1_0430.txt（dbcaa4493314d8e3）是 290538 65,582 MiB、290539 66,082 MiB、04:31:36，与报告一致。
- 接力：relay_status.json phase anneal，message “running (configs/data/anneal_ab_B.yaml), 28612 is the last step”，warnings {}；relay.log 285 行，没有 WARNING、fail、not idle。

### 5. 派生脚本

- 路径映射：23 个派生文件里检查点路径的每一处用法都经过 `%`（`C % s`、`R + _CkptPath(…) % step`、`(C % P) + 'model.pt'`、`R = C % S` 后再拼 meta.json / model.pt / optim.pt），没有先拼接再 `%`、`.format` 或 os.path.join 绕过映射的写法。检查点以外的文件：meta.json 只有 ckpt 读，走的是映射后的目录；按步数命名的缓存和中间文件（floor_all_<step>.json、ablate3_<step>.json、a_cache_a24000.json、logit6_23000_24000.json 等）都在 lm05b_agents 下，阶段 1 和退火的步数不会重名；模型配置（main_hybrid_acap.yaml）、验证数据（data/tok/）、分词器、stage1_mix_en55.yaml 与步数无关；没有脚本读 runs/a800x2_s1 下的 metrics.jsonl 或 config.json（小表脚本读的是 runs/a800x2_anneal/metrics.jsonl）。没有漏掉的路径。
- 输出不覆盖：`set -C` 只管 shell 重定向；由 Python 写的输出（ablate3/4/5/6 的 JSON、floor_all_23000/24000、floor2_24000.json、logit6、logitsplit、sink20、heads 的 flags 和缓存、b095）都在启动脚本的存在检查里（ablate6 用 glob），小表和 ab6_a24000_vars.txt 用 'x' 模式打开。
- 测量集合和 00:55 第 (1) 条一致：ckpt、floor、floor2、swap（7671 读阶段 1）、0.95 流程（ablate3、ablate4、cfpos、ablate5、b095）和单头基线（ablate6）、qkchan2、qkchan、logit6 (23000, 24000)、qkpair 和 qkall (23000, 23500, 24000) 按每千步折算、gain23、ext_diag、extsum、diag3、logitsplit、sink20、heads（及 flip）、z-loss 条件、l23p19、l03p17 都有；dupnll、did、链 D（did201、clean32、reread、reread2、adesc）和链 F 的 l03p16、l03c117 都不在。多出的 wq 和 l23p17 由决定单第 (2) 条定了。rec、val、tput 是阶段 1 专用的，不派生，NOTES 说清了。
- 步数：P 23000、H 23500、N 24000；floor2 (7671, 23000, 24000)、swap (7671, 24000)、ablate4 的 cf 参照 7671 读阶段 1；cfpos 读 22889 已有的 JSON；heads 的 AS 22000/22889/23000/24000、FS 加 23000、24000；22000、22889、7671 的检查点都在 runs/a800x2_s1/ckpt。
- 链：CUDA_VISIBLE_DEVICES 置空、OMP/MKL 3 线程、每个 python 都 nice -n 19；A、B 同起，C 等 A 的 done，任何时刻最多两条重链；compute-apps 在开跑前、约 2 分钟、最长那项开始约 60 秒、全部结束后写进 gpu_*_a24000.txt；派生文件里没有 -m lm05b.train 和 run_train.sh（我 grep 过）；读 P 的都在链 A（ckpt 第一项），链 C 读 P 的两项在链 A 之后约半小时内开始，离 25000 存盘（约 12:30）还有约 3 小时。等待和启动命令各有一个小问题（次要 9、10）。
- 小表：行（22889 取 22:40 的输出、23000、24000）、相邻两行、×1000/步距的折算都按 00:55 写了；22:40 六个输出的格式我在实例上用同一组正则试过，都能解析（floor2 五个头、ckpt 的 A 和 norm 行、qkchan2、ext 的 out 和 attn、sink20 每层 20 个值、logitsplit 的 math top 位置 684、14.65）。但它对 22889→23000 这段的处理和决定单不符（重要 1）。
- 文件里没有实例标识（地址、端口、令牌、UUID、机器名都 grep 过，没有命中）。
- N 做成参数：plan() 对 24000–28612 的 P、H、保留集、行、缓存都对：25000 时 23000 已删、heads 从 a_cache_a24000.json 取；28612 时 P 27500、H 28000（保留 27500、28000、28500、28612），logit6 按实际的 1,112 步折算（per = 1000/(b − a)），qkall 按 500 和 612 步折算，小表最后一段 612 步按 ×1.634 折算；N 不在网格上、小于 24000、非登记的 N 不给 --prev 都会停。接力在退火结束后先查数据盘不少于 6 GiB 再平均，它不删检查点，所以最后一次 P、H 一直在。

### 6. 下一次检查的时间和提醒草稿

- 按第 23010–23280 步的记录是每步 14.679 秒，评测加存盘约 108 秒：第 23500 步约 06:17、第 24000 步约 08:21、24500 约 10:26（删 24000 的 optim.pt）、25000 约 12:30（删 23000）、26000 约 16:38（删 24000）、第 28612 步约 12-31 03:28。08:35 那次合适（第 24000 步存盘后约 14 分钟，提醒里也写了没评完就每 5 分钟看一次）；提醒里的“约 12-31 03:15”晚了一刻钟左右（次要 12）。

### 7. 计划能否达到目标

- 选 B 之后英文的风险写到了（B 的英文比重 0.165、长退火可能比 400 步外推的收益小），但要按阻断 1 改掉“落在 A 两次重跑的波动里”这一支撑；口径 (c) 只写了一半（次要 6）。

## 发现

### 阻断

**阻断 1：A_rep 是登记的重复探针，不是“A 的配比再跑一次”；“两次训练之间的差”“B 落在 A 两次之间的波动里”和要登记的“教训”都不成立。**

- 证据：
  - anneal_ab_Arep.yaml（81f153fcd2830fef，容器和实例一致）开头：A 的配比，但英文 HQ 源 fineweb_edu_score4 换成它的子集 meta_rep_sub.json，约 78.6M token，400 步臂抽 125.8M 英文 HQ token，读约 1.6 遍；“A_rep is a probe: it can never be the anneal mix”；源 0 改名 en_web_edu_hq_rep。
  - ab_decide_v2.py 文档串：“A_rep = A's mix with the English HQ slice replaced by a ~79M-token subset of it, read about 1.6 times in 400 steps”；规则 2：“A_rep repeats more than any anneal would … 'no difference' is strong evidence that the repetition in A costs nothing measurable”；规则 3：“A_rep overstates the harm, so 'difference' is weak evidence”。
  - 设计 anneal_ab_design_1820.md 第 25–31 行：“重复探针：直接量‘读第二遍’的代价”，“A_rep 与 A 只差重复，不差来源”。
  - relay_status.json 的 rep_subset：train_tokens 78,643,209、windows 19,200、slice_tokens 991,799,211、expected_passes 1.6。decisions.md 里登记的 A_rep 也是“A's mix with the English HQ slice replaced by a 63-97M-token subset read about 1.6 times”。
- 受影响的地方：
  - 报告摘要第 1 条（“A 的配比再跑一次”“这是两次训练之间的差别”）、第 2 条（“B 和它们的平均只差 0.001–0.002，落在 A 自己两次之间的波动里”）；
  - 第 2 节开头（“用 A 臂的配比重跑一次……看 400 步的臂自己有多大的波动”）、表下第 1 条（“同一个配比重跑一次……两次训练之间的差别（数据顺序不同）”）、第 3 条（“把 A 的两次当成同一配比的两个样本取平均”）、第 4 条（“拿 A 的两次来比……0.69%（A_rep），平均约 0.49%”）；
  - 改进建议 3（“也落在 A 两次重跑的波动里”）、4（“同一配比的 400 步臂重跑一次，英文去副本就差 0.0038……以后每个配比至少跑两次”）；
  - entry_0430.md（“A's mix run again”“a difference between two training runs”“Taking A and A_rep as two samples of A's mix, B - their mean is …”）；
  - decision_0430_draft.md 第 (3) 条（“one mix's 400-step arms differ by 0.0038 in E (A against A_rep)”，会作为教训登记进 decisions.md）和第 (4) 条（“A's two runs give 0.28% and 0.69%”）。
- 正确的读法：E(A_rep) − E(A) = +0.00385 远大于评测抽样标准误（0.00015），不是评测噪声；它是“英文 HQ 在 400 步里读第二遍（比任何退火都更集中）”的代价加上训练本身的随机差异，两者分不开。按登记规则，这是“有差别”的弱证据，所以选 B。三个臂里没有同一配比的重复，**400 步臂本身的训练波动没有测过**。A_rep 只换了英文源，代码验证却也差了 0.0045（比英文还大），这提示 400 步臂之间的差别里有不少不是英文重复本身造成的，单次比较的不确定度没测过，和“证据弱”一致，但不能说成“同一配比的波动”。B − A 的英文去副本 +0.0038（评测标准误 0.00007）是 B 的英文代价，实打实测到，是否超出训练波动不知道。
- 建议改法：
  - 把 A_rep 一律写成“重复探针（A 的配比，英文 HQ 换成约 78.6M token 的子集、400 步内读约 1.6 遍）”；
  - 第 2 节表下第 1 条改为：“重复探针五个领域都比 A 差一点，英文去副本差 0.00385；评测抽样的标准误只有 0.00015，所以不是评测噪声。按登记规则这是‘有差别’的弱证据（探针的重复比任何退火都集中，会高估害处），选 B。三个臂里没有同一配比的重复，400 步臂本身的训练波动没有测过；探针只换了英文源，代码却也差了 0.0045，所以单次 400 步比较的不确定度可能不小。”
  - 删掉“A 的两次平均”“落在 A 两次之间的波动里”“平均约 0.49%”；A_rep 的 32 篇外推（0.69%）要留，就写成“重复探针（不会被选）”；
  - 改进建议 4 和决定单第 (3) 条的教训改为：“三个 400 步臂里没有同一配比的重复，单臂的训练波动没有估计；以后用短臂比较配比，至少让一个配比跑两次来估这个波动，或者把臂拉长。这次的选择不变。”（依据是“没测过”，不是“差 0.0038”。）
  - 决定单第 (4) 条删去“A's two runs give 0.28% and 0.69%”，改为“arm A's was 0.28%”；条目里删去“Taking A and A_rep as two samples …”那句，A_rep 后面的说明换成重复探针；
  - 改进建议 3 删去“也落在 A 两次重跑的波动里”，改为“选 B 的依据是‘弱证据’，B 的英文代价（去副本 +0.0038）是测到的”。

### 重要

**重要 1：小表脚本把 22889→23000（111 步、×9.01）这段的涨幅写进单头线 R，并存进 track_a24000.json 带到以后各次；同一段还会让汇聚的“连续两次”和 heads 的 (iii) 在 N = 24000 就标出来。这和决定单第 (2) 条“这一段只作描述，判定从 23000 → 24000 算起”不符。**

- 证据（out/check_a24000_track.py，028773b4ca713bac）：
  - NEW = (23000, 24000)，单头“更大的千步涨幅”循环里的条件是 `b['step'] in NEW`，所以 (22889, 23000) 这段也算；超过就 `Rst[h] = v`、线改成 0.95 − v；
  - out['R'] 和 out['lines'] 写进 track_a24000.json；N = 25000 的小表 `Rst = prev['R']` 接着用，之后每次都沿用这个 R，单头基线的集合（每多一个头约 10 分钟）和登记的线都会被一段 111 步、横跨阶段切换的涨幅永久改掉；
  - 汇聚：`two = r[-2] >= 0.03 and r[-1] >= 0.03`，N = 24000 时 r[-2] 就是 22889→23000 这段（×9.01），脚本会印 “FLAG”；
  - heads（0aaea8639e93d5e6）的 (iii)：FS 最后三个是 22889、23000、24000，第一段按 ×1000/111 折算，标出来会写进 heads_a24000_flags.txt、触发 flip。
- 会不会真的触发：22:40 的 floor2 里 h14 在第 22889 步是 0.9025（我读了 floor2_2240.log），R_h14 只有 0.0185、R_h11 0.0225，111 步里涨 0.0021、0.0025 就会超过，这么小的变化在检查点之间很常见。
- 决定单第 (2) 条本身也要理顺：它说 heads 的 (ii) 用 22000、22889、23000、24000 四个点判（含 22889→23000），同时又把“三次上升”列进“只作描述”的清单（次要 2）。
- 建议改法（由测试评估智能体改 mk_anneal.py 里小表的模板，重派生，重跑 test_derive.py，更新 MANIFEST、NOTES、决定单第 (2) 条里的三个哈希，交红队看这次的差异后再放到实例上）：
  - 单头 R 只用起点 ≥ 23000 的段更新；22889→23000 这段照印折算值，标“descriptive (111 steps across the switch; 12-30 decision (2))”，不写进 R；
  - 若按决定“它让单头基线多加了头，照跑”，可以另算一个只用于这次的集合（标明来自描述段），但 track_a24000.json 里存的 R 和线只来自计入的段；
  - 汇聚的“连续两次”和 heads 的 (iii)：两段都要起点 ≥ 23000 才判，N = 24000 时印“需要两段计入的区间，这次只描述”；heads 的 (iii) 若因这一段标出，标“descriptive”，flip 照跑；
  - 加一个容器测试：合成数据里让 22889→23000 的涨幅超过 R，检查 track_a24000.json 的 R 不变、N = 25000 的线不变。
  - 不改脚本的话，至少要在提醒里写明：N = 24000 的输出里凡来自 22889→23000 这段的 FLAG 和线都只作描述，并在第二次退火测量之前把 R 恢复成登记值——但 track_a24000.json 是 'x' 模式写的、N = 25000 直接读它，人工改很别扭，所以建议改脚本。

### 次要

1. **判法澄清要连“连续两次”一起写清，并把理由写进去**（报告第 6 节、决定单第 (1) 条、提醒第 2 步）。现在只写了“此前最低”。建议写法见文末；提醒第 2 步可直接写数：第 23500 步不高于 0.95351 正常，高于 0.95511 报警，中间记一笔；“连续两次都升”最早是第 23500、24000 步都比上一次高。
2. **决定单第 (2) 条内部的不一致**：“heads (ii) is judged on 22000, 22889, 23000 and 24000”与“the 22889-23000 segment … is descriptive only for the scaled rise rules ('larger 1000-step rise', 'two in a row', 'three rises'), counting starts with 23000-24000”冲突（(ii) 就是“A 连升三次”）。(ii) 是方向加总幅（≥ 5%），不按千步折算，带上这一段不会被放大，可以照第 3 条判；建议把“三次上升”从清单里拿掉，写明“只作描述”管的是按千步折算的几条：单头千步涨幅（R 不更新）、汇聚和 (iii) 的连续两次。
3. **训练记录的范围写得不准**（报告第 3 节、条目）：到第 23060 步，梯度范数是 0.053–0.160（草稿 0.08–0.16）；logz 1.98–2.60，前五条都在 2.29 以上（草稿“2.04–2.60，开头两条偏高”）；ZClip 阈值 0.149–0.189（草稿 0.15–0.17）；吞吐除了 22890 预热（51.6k）和 23010（69.3k），22910（68.8k）也是每 100 步的低值，低值都在按源 loss 那条（x01 步）之后的 x10 步：22910、23010、23110、23210。到第 23280 步，logz 已降到 1.82–1.93，梯度 0.05–0.13，都正常。
4. **第 23000 步变化的解释**：方向和配比、来源的改动一致，也标了“只是描述”，大体站得住。两处收一收：数学的比重从 0.10 升到 0.16，验证几乎没动（+0.0003），没提；“退火收益要等学习率降下来才显出来”是预期，不是观测，写成“预期”。代码可以补一条依据：B 臂 400 步后代码验证 0.93481，仍比第 22889 步高 0.0009（A 臂比第 22889 步低 0.0009），code_anneal 对代码验证集帮助小，这和“代码验证可能整段都不降”的风险一致。
5. **B 支外推“偏保守”要加限定**（摘要第 3 条、第 2 节第 4 条、决定单第 (4) 条）：按 20:10 的登记，400 步臂是整段退火收益的下界；但 B 的长退火里英文只占 0.165，这个下界对英文不一定成立，计划一节已经说了“往反方向拉”，摘要和第 2 节写“偏保守”时应带上这句。
6. **口径 (c) 只写了一半**（“计划能否达到目标”第 1 条）：登记的 (c) 是同算力下英文完形持平或接近持平，加上中文、代码、数学的比特/字节优势（01:40 报告就这样写）。后一半这次没评，而代码验证第 23000 步升了 0.021；建议补一句“中文、代码、数学的比特/字节优势要在退火后对照，代码验证在退火里可能不降，见风险”。按阻断 1 改后，英文那条的支撑也要换。
7. **吞吐分窗两臂口径不一**：A_rep 把 01:40 检查最后的读取单列，B 臂的安静窗却含 01:40 检查自己在 B 臂运行时的读取（01:41:07 起）。我按 01:41:07–01:55:38 单列试算：6 条，中位 71,656.5，比安静（25 条 71,607）+50，p 0.71，结论不变。建议写一句。下一次分窗要排除：本次红队两段（05:24:17–05:27:11、05:36:13）和 04:30 检查自己的读取时段；退火的 22890（预热）和每 100 步的低值（22910、23010……）单列（提醒第 3 步现在没写低值单列）。
8. **磁盘：补上接力的停机线**：relay_after_stage1_v2.sh 运行中连续两次读到数据盘低于 RUN_STOP_FREE_GB（6 GiB，relay_status.json 的 settings）就给训练发 SIGTERM（写检查点时不读）；平均前也要求不少于 6 GiB。存盘瞬间的最低约 7.76 GiB 离这条线约 1.8 GiB，平时（4 个 model.pt 加 1 个 optim.pt）约 11.9 GiB。够用，但余量写出来，以后有人往数据盘放大文件时心里有数。
9. **链 C 的等待没有上限**：`while ! grep -q '^done' chainA_a24000.log; do sleep 10; done`。链 A 若在它自己的入口检查处退出（不写 done），链 C 和启动脚本会一直等，gpu_end_a24000.txt 也不会写。启动脚本已先查过同样的输入输出，所以只在竞态或文件被删时发生；建议加上限（如 90 分钟）或在链 A 已退出又没有 done 时退出并记一行。
10. **启动命令**（NOTES 第 1 节）：`cd … && set -C && nohup bash check_a24000_start.sh > start_a24000.log 2>&1 &` 会把 noclobber 留在主智能体共用的终端 2 里（之后那个终端里的 `>` 都不能覆盖已有文件），也没有 browser_helpers.js 规定的 setsid 和 `< /dev/null`。建议：`cd /root/autodl-tmp/lm05b_agents && (set -C; nohup setsid bash check_a24000_start.sh > start_a24000.log 2>&1 < /dev/null &)`。
11. **MANIFEST.txt 末尾 5 行是另加的**：mk_anneal.py --manifest 写出的只有前 31 行，末尾“derivation tools and notes”5 行（mk_anneal.py、test_derive.py、NOTES.md、test_derive.log 的哈希）是后加的；值我核过都对。NOTES 第 1 节说 MANIFEST“由 mk_anneal.py --manifest 写出”，在实例上重派生核对时只能核前 28 个文件行，写清楚即可。改了重要 1 以后这几行要一起更新。
12. **提醒草稿的几处**：退火结束按现在的速度约 12-31 03:28（草稿“约 03:15”）；第 2 步按次要 1 写数和“连续两次”的起点；第 3 步按次要 7 加上红队和 04:30 检查的时段、预热和每 100 步低值单列；第 4 步要和修好的小表脚本一致（若按重要 1 改了脚本，就不必再靠人工改判；派生文件的哈希以新的 MANIFEST 为准）。

## 其他观察（不算发现）

- 所有核过的哈希都对上（见下表）；ab_decision.json 的 7 个输入哈希和实例上的文件逐个相同；25 个来源和 3 条 22:40 链的哈希在容器、实例和 mk_anneal.py 里三处一致；启动脚本要核的 v3.1 四个文件在实例上就是 915b43eef8b31e5a、d135de36e2a4db15、700d1ff483b2a982、bc5f138b2b11ead7，它要的 22:40 输入（六个输出、ablate4v2_22889_cf-pos.json、14 个 floor_all）都在，实例上还没有任何 a24000 文件，所以 08:35 启动时不会因为这些停下。
- 重跑 test_derive.py：10 组全过，输出和 test_derive.log 逐字相同，约 15 秒。独立派生的 28 个文件和 out/ 逐字节相同。
- 第 23000 步的验证比第 22889 步高 0.00157，但退火已经在往下走：训练 loss 从 2.21（23000）到 2.15–2.20（23270–23280），logz 从 2.06 降到约 1.85，都与学习率下降一致；第 23500 步（约 06:17）才是判法第一次下判断。
- 改进建议：除了上面各条，建议把“重复探针”和“同配比重复”的区别写进以后 RSI 流程的配比比较模板：探针量的是某个因素的代价，估不了噪声；要估噪声就得有同一配比的重复。这比“每个配比至少跑两次”更省 GPU。
- 我在容器里留下的工作文件：/tmp/rt0430/data.json、ab.py、tput.py、timing.py、test_rerun.log、mk_run.log、out_hashes.txt、myout/（独立派生）、myout_MANIFEST.txt、derive_copy/（测试用副本，含 _test/）。

## 占位符的建议（主智能体自行取用）

- @@REDTEAM@@（报告开头），例如：红队（独立子智能体，只用 contents API 的 GET 读实例：05:24:17–05:27:11 和 05:36:13，不写文件、不用终端、不碰 GPU）复核了整次检查和第一次退火测量的派生脚本：报告里的数都从原始输出复现（A/B 规则和 7 个输入哈希、第 23000 步、lr/scale、吞吐分窗逐条一致），A/B 决定按登记规则执行无误；阻断 1 条：A_rep 是登记的重复探针（英文 HQ 换成约 78.6M token 的子集、读约 1.6 遍），不是 A 的配比再跑一次，“两次训练之间的差”“B 落在 A 两次之间的波动里”和由此得出的教训都已改正；重要 1 条：小表脚本会把 22889→23000 这段的 ×9.01 涨幅写进单头线并带到以后各次，已改脚本、重派生并复核；次要 12 条。判法里“此前”只算退火自己的评测，是原文的自然读法，“连续两次”也从第 23500 步算起。
- 决定单里红队那一句（@@RT@@），例如：The 04:30 red team (redteam/rt_check_0430.md; read-only GETs 05:24:17-05:27:11 and 05:36:13, left out of the next quiet throughput window) recomputed every number from the raw outputs (the A/B rule and its 7 input hashes, the 23000 eval, lr/scale, the throughput windows record by record) and found 1 blocking issue (A_rep is the registered repetition probe, A's mix with the English HQ slice replaced by a 78.6M-token subset read about 1.6 times, not a rerun of A's mix: the 'two runs of one mix' reading, B 'within A's two runs' and the lesson drawn from it are withdrawn), 1 important (the small-table script carried the x9.01 rise of the 22889-23000 segment into the single-head lines it saves for later checks, against (2); fixed, re-derived and re-reviewed before the files go to the instance) and 12 minor; all are adopted below, in the report and in the next reminder; the reading in (1) is the rule text's natural one.
- 决定单第 (1) 条的建议写法：(1) A reading of 02:45 item (1), written after 23000 was seen (23000 is 0.00157 above 22889) and before any later eval: 'more than 0.0016 above the lowest earlier eval' and 'higher at two evals in a row' count the anneal's own evals from 23000 on: the rule lists the anneal's evals, compares each eval from 23500 with the previous one and names 22889 only in 23000's exception, which allows 23000 up to 0.01 above it (counting 22889 would make 23500's tolerance far stricter than that); so 23500 is an alarm above 0.95511 (23000's 0.95351 + 0.0016), the first possible 'two in a row' is 23500 and 24000, and the two readings differ only for a 23500 between 0.95354 and 0.95511, which is above 23000 and so recorded and looked at again either way; each check also lists the mean's and each domain's difference from 22889 (descriptive); the rule itself is unchanged.
- 决定单第 (2) 条里那一段的建议写法：the 22889-23000 segment (111 steps across the switch, x9.01 per 1000 steps) is descriptive only for the rules scaled per 1000 steps: the single-head 'larger 1000-step rise' (its line R is not updated from it) and the 'two in a row' of the sinks and of heads (iii); heads (ii) (three rises and +5% in total, not scaled) is judged on 22000, 22889, 23000 and 24000; counting starts with 23000-24000; any single-head baseline or flip it adds still runs (CPU time only). 改了脚本以后，(2) 里 mk_anneal.py、MANIFEST.txt、NOTES.md 的哈希换成新的。
- 决定单第 (3) 条的建议写法：(3) A lesson for later mix choices, recorded in the plan only: the three 400-step arms include no rerun of one mix (A_rep is the repetition probe), so the run-to-run spread of a 400-step arm is unknown (the probe changed only the English source, yet code moved by 0.0045); a later mix probe runs at least one mix twice, or uses longer arms, to measure it; this check's choice stands.
- @@RT_WINDOW@@（提醒第 3 步）：05:24:17–05:27:11 和 05:36:13（另外 04:30 检查自己的读取时段也不进安静窗）。

## 核对过的哈希（sha256 前 16 位）

| 文件 | 容器 | 实例 |
|---|---|---|
| sync/s0430/report_draft.md | c85c7432d54c4b47（复核前后相同） | — |
| sync/s0430/entry_0430.md | acbb2471c810b094（复核前后相同） | — |
| sync/s0430/decision_0430_draft.md | 5ce4c07bbb3e7fbd（我开始时读到的，复核前后相同） | — |
| sync/s0430/next_check_0835_draft.txt | d3a5b38ea15f8064（我开始时读到的，复核前后相同） | — |
| decisions.md | 72288ba537c27c21（上传包） | 72288ba537c27c21（lm05b_agents/，304,286 字节） |
| derive/mk_anneal.py | 3dc8b366b6815d3c | 还没放 |
| derive/test_derive.py | 3a1da6170b48ceaf | — |
| derive/NOTES.md | c026b43d27005936 | — |
| derive/test_derive.log | f3fc02f2bcc44251（我重跑的输出逐字相同） | — |
| derive/MANIFEST.txt | 3b3bdde0736015e2（28 个文件行与 out/ 逐个相同） | — |
| out/ 的 28 个文件 | 与 MANIFEST 一致；独立派生逐字节相同 | 还没放（实例上没有 a24000 文件） |
| 25 个来源脚本和 check_2240_chainA/B/C.sh | 与 mk_anneal.py 钉死的值一致 | 一致（28 个逐个核） |
| relay_v2/ab_decide_v2.py | 48e4cf7e25c12a1b | 48e4cf7e25c12a1b |
| relay_v2/ab_decision.json | — | a8fb36ce0760775f（5,499 字节） |
| relay_v2/ab_outcomes.json | — | d697f516e46dab3a |
| relay_v2/ab_A_dedup.json | — | 82e8b0a2ca01fc8d |
| relay_v2/ab_B_dedup.json | — | 3971e5c53e8a2de5 |
| relay_v2/ab_A_rep_dedup.json | — | 78d8938b0c2a337b |
| relay_v2/s1_22889_dedup.json | — | cd50a479ef19bbe8 |
| runs/a800x2_ab_A/metrics.jsonl | — | 33d74e8c0795cd60（= ab_decision 的输入） |
| runs/a800x2_ab_B/metrics.jsonl | — | 3ba952452417c7ca（= 输入） |
| runs/a800x2_ab_A_rep/metrics.jsonl | — | 5fa8d65d13c36a1f（= 输入） |
| gpu_read1_0430.txt | — | dbcaa4493314d8e3 |
| lm05b/configs/train/a800x2_anneal.yaml | — | c8ba592c3156aaba（= 登记） |
| lm05b/configs/data/anneal_ab_B.yaml | 0a5db72f26513ddb（relay_v2/configs） | 0a5db72f26513ddb |
| lm05b/configs/data/anneal_ab_Arep.yaml | 81f153fcd2830fef（relay_v2/configs） | 81f153fcd2830fef |
| lm05b/configs/data/anneal_mix.yaml | — | e80f7d1262f6f9dd |
| lm05b/configs/data/stage1_mix_en55.yaml | — | e0bcc6e1961fe17d |
| lm05b/configs/model/main_hybrid_acap.yaml | — | 1e63f4665e46eb70 |
| lm05b/lm05b/config.py | — | 915b43eef8b31e5a（= 启动脚本核的 v3.1） |
| lm05b/lm05b/model/gdn.py | — | d135de36e2a4db15（= v3.1） |
| lm05b/lm05b/data/loader.py | — | 700d1ff483b2a982（= v3.1） |
| lm05b/lm05b/train.py | — | bc5f138b2b11ead7（= v3.1） |

## 补充：派生修复的复核（v2）

- 复核时间：05:55–06:00（实例本地时间），只在容器里看。**这一节没读实例**；涉及实例的事实沿用上文两段读取（05:24:17–05:27:11、05:36:13）和上传包里以前在实例上跑过的脚本。
- 复核对象：测试评估智能体按上文重要 1 和次要 9、10、11 改的 v2：mk_anneal.py 616d3caaa20edb12、test_derive.py 9c50dd1625e87572、NOTES.md cf5e3b7c31a2cc83（新增第 0 节）、MANIFEST.txt ccda9a2ef3a6c8bf、test_derive.log 5151a6d0ba222e35、diff_v1_v2.txt 07fc70924663b068；旧的 out/ 在 out_v1/。
- 做法：读 diff_v1_v2.txt 和 6 个改了的生成文件的全文，逐个比 out/ 和 out_v1/（确实只有 track、heads、chainA、chainB、chainC、start 变了，其余 22 个逐字节相同）；自己用 v2 的 mk_anneal.py 派生到 /tmp/rt0430/myout_v2，和新 out/ 比；在 /tmp/rt0430/derive_v2 重跑 test_derive.py；另用一个假的链 A 实跑了链 C 新的等待循环（从派生文件里原样截出）。都用 nice 19。

### 结论：修复落实了重要 1 和次要 9、10、11，可以放到实例上。阻断 0 条，重要 0 条，次要 1 条（可选的加固）

### 逐项核对

1. 重要 1：
   - **R 和线只用起点 ≥ 23000 的段更新**：小表的循环里 `a['step'] < COUNT_FROM`（23000）的段只记进 desc_rise、印“descriptive (111 steps across the switch; 12-30 04:30 decision (2)): not used for R or the line”；只有起点 ≥ 23000 且大于登记值的段才改 Rst。存盘的 out['R']、out['lines'] 和 judgments.watched.R 都来自 Rst。测试断言 track_a24000.json 的 R 与登记值相同、线等于 0.95 − R。
   - **只靠描述段到线的头另算一个只供这次用的集合**：`reach_desc` 的条件是“没到计入的线，但 share ≥ 0.95 − max(R, 描述段涨幅)”。它并进 ab6（写进 ab6_a24000_vars.txt，链 C 照跑），记在 judgments.watched.descriptive.added_this_check_only，不进 R。测试断言这个集合是 [11]，并印出“only by the descriptive segment”。
   - **汇聚的“连续两次”**：`counted2 = rows[-3]['step'] >= 23000`。N = 24000 时 rows[-3] 是 22889，印“needs two counted segments, descriptive only this time (True/False)”，不标 FLAG，json 里放在 two_in_a_row_descriptive 下。水平 0.75 照判。
   - **heads 的 (iii)**：`f3d = f3 and FS[-3] < 23000`，打印成“descriptive (iii)”、不标 FLAG。标签带“(descriptive: 111 steps across the switch …)”，仍写进 heads_a24000_flags.txt，所以 flip 照跑（测试断言 flags 是 2:1、5:12）。
   - **(ii) 不变**：f2 一行没动，仍用 AS = 22000/22889/23000/24000。L5 h12 只用最后一段，照常判。
   - **N = 25000 起照常判**：NEW = (25000,)，唯一的新段 24000→25000 起点 ≥ 23000；rows[-3] = 23000，counted2 为真；FS[-3] = 23000，f3d 为假。测试断言 N = 25000 时：h11 的 R 仍是 0.0225、线 0.9275；h4、h14 按计入的段重算；汇聚的连续两次标 FLAG；(iii) 标 FLAG。跳过一次检查（--prev）时，新加的两段起点都在 24000 以后，也照常判。
   - QK (4b) 和 14:40 那条本来就只用最后一段（23000→24000），不受影响。
2. 链 C 的等待：
   - 上限 5,400 秒（90 分钟）。`pgrep -f 'check_a24000_chainA\.sh'` 找不到链 A 时，等 5 秒再查一次 done，没有就记一行退出；中间链 A 刚写完 done 就退出的情形也接住了（sleep 5 后 break）。
   - **pgrep 的模式不会碰到训练进程**：训练的命令行是 run_train.sh 和 lm05b.train 的 worker，不含 check_a24000_chainA.sh；接力是 relay_after_stage1_v2.sh。模式只写在链 C 的脚本文件里，不在任何进程的命令行上（链 C 的命令行是 bash check_a24000_chainC.sh），所以不会出现 12-28 红队 R2 说的“bash -c 里的等待循环匹配到自己”。pgrep 只读 /proc，不发信号。
   - 实例上有 pgrep：22:40 的 check_2240_chainD.sh 就用 `pgrep -f 'check_1010_did201.py'` 等过，abl_start.sh 也用过。
   - **命令行里没有训练入口的字样**：v2 的 28 个文件 grep 不到 lm05b.train 和 run_train；pgrep 自己的命令行是 pgrep -f check_a24000_chainA\.sh；测试的“no forbidden command text”也过了。
   - 实跑：假链 A（命令行 bash check_a24000_chainA.sh，12 秒后写 done）按启动脚本的方式先放到后台，紧接着跑截出的等待循环。它没有提前退出，在链 A 写 done 后的下一轮（共 20 秒）继续往下走。测试第 6 组测了反面：链 A 不在、没有 done 时立刻退出并只记一行。
3. 启动脚本：
   - 先 sleep 120 写 gpu_after2m，之后每 10 秒对三条链用 `kill -0` 查一次；已退出的用 `wait` 取退出码，逐条记“chain X exit rc”，没写 done 的另记一行。
   - 从起链算 10,800 秒（180 分钟）还有没结束的链，就记一行，然后写 gpu_end、echo done。剩下的链在 setsid 的会话里照跑，不受影响。gpu_end 在两种情况下都写（启动脚本开头的存在检查里有它，noclobber 不会挡）。
   - 180 分钟够用：链 A 约 28 分钟，链 C 最多等 90 分钟再加它自己的运行时间（4 个变量约 27 分钟，每多一个头约 10 分钟）。
4. 启动命令：NOTES 第 1 节和启动脚本头注释都是 `cd /root/autodl-tmp/lm05b_agents && (set -C; nohup setsid bash check_a24000_start.sh > start_a24000.log 2>&1 < /dev/null &)`。noclobber 只在子 shell 里，共用终端 2 的设置不变。三条链头注释里的手动写法也改成了子 shell 加 `< /dev/null`。
5. 重派生和测试：
   - v2 的 mk_anneal.py 在 /tmp/rt0430/myout_v2 派生的 28 个文件和新 out/ 逐字节相同；`--manifest` 写出的 31 行和 MANIFEST.txt 前 31 行相同。
   - 末尾 5 行列的 mk_anneal.py、test_derive.py、NOTES.md、test_derive.log 的哈希和字节数与实际文件一致，NOTES 第 1 节写清了它们是事后追加的（次要 11）。
   - test_derive.py 重跑 11 组全过，输出和 test_derive.log 逐字相同。
   - v2 的文件里没有实例标识。

### 次要（可选）

1. **链 C 判“链 A 已退出”只看一次 pgrep**：第一次找不到，等 5 秒后只复查 done，不复查进程。
   - 链 A 先于链 C 起，链 C 到第一次 pgrep 之前还要做十几项文件检查、起 ls 和 date，启动时的竞态实际上碰不到（我的实跑也没碰到）。要加固，可以在 5 秒后再 pgrep 一次，两次都找不到才退出。
   - 另外，检查期间若在实例上跑命令行里含 check_a24000_chainA.sh 的命令（例如 cat 它，或 sha256sum check_a24000_* 展开后的参数），pgrep 会把它当成链 A。最坏只是把“链 A 已退出”的判断推迟到 90 分钟上限，方向是安全的。tail -f chainA_a24000.log 不匹配。不改也可以。

### 其他观察（不算发现）

- 小表 L23 第 (2) 条在 N = 24000 是拿第 24000 步和第 22889 步比（1,111 步，横跨阶段切换），v2 没把它标成描述。L23 的三条在退火期间本来就只作测量（00:55 第 (1) 条），不影响任何判定；想统一的话，可以在那一行注明“跨阶段切换”。
- 报告草稿 report_draft.md（仍是 c85c7432d54c4b47）第 7 节还是旧哈希（mk_anneal.py 3dc8b366b6815d3c、MANIFEST.txt 3b3bdde0736015e2、NOTES.md c026b43d27005936）和“10 组全部通过”。要换成 v2 的哈希、11 组，并补一句 v2 的改动：
  - 小表和 heads 里描述段的处理；
  - 链 C 90 分钟、启动脚本 180 分钟的上限；
  - 新的启动写法。

  决定单草稿里已经是新哈希。05:58 我看到的草稿哈希：entry_0430.md bac22f37603d2353、decision_0430_draft.md dce7f43d2371fc9b、next_check_0835_draft.txt 45933705fdc1b037。这是主智能体在我第一次复核之后改的，我没动。提醒第 4 步“28 个 check_a24000_* 文件、核对哈希和 MANIFEST.txt 一致”以 v2 的 MANIFEST（ccda9a2ef3a6c8bf）为准。
- 决定单里红队那一句可以补半句：“the derived set's fix (v2: mk_anneal.py 616d3caaa20edb12, MANIFEST.txt ccda9a2ef3a6c8bf) was re-reviewed in the container (re-derived byte for byte, 11 test groups passed; 0 blocking, 0 important, 1 minor, optional)”。

### 这一节核对过的哈希（sha256 前 16 位）

| 文件 | v2（derive/out/ 等） | v1（out_v1/） |
|---|---|---|
| mk_anneal.py | 616d3caaa20edb12 | 3dc8b366b6815d3c |
| test_derive.py | 9c50dd1625e87572 | 3a1da6170b48ceaf |
| NOTES.md | cf5e3b7c31a2cc83 | c026b43d27005936 |
| MANIFEST.txt | ccda9a2ef3a6c8bf | 3b3bdde0736015e2 |
| test_derive.log | 5151a6d0ba222e35（我重跑的输出逐字相同） | f3fc02f2bcc44251 |
| diff_v1_v2.txt | 07fc70924663b068 | — |
| check_a24000_track.py | d2813361bfd336b8 | 028773b4ca713bac |
| check_a24000_heads.py | 7f5ceaba5ca7ba29 | 0aaea8639e93d5e6 |
| check_a24000_chainA.sh | a20695d150c62220 | 803d48271b7be664 |
| check_a24000_chainB.sh | 2a3091200b0203ad | 9bb06cf9e319c06f |
| check_a24000_chainC.sh | 38d0005221bb0510 | c07c0f848e1e580d |
| check_a24000_start.sh | 048e4f4589af9fe8 | 0b928a78878b596f |
| 其余 22 个生成文件 | 与 v1 逐字节相同 | — |

这一节新留下的工作文件：/tmp/rt0430/derive_v2/、myout_v2/、myout_v2_MANIFEST.txt、mk_run_v2.log、test_rerun_v2.log、pg/（等待循环的实跑）。
