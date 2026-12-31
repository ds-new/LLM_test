# 红队复核记录：2026-12-30 08:35 检查（lm05b，第一次退火测量，N = 24000）

- 日期：2026-12-30
- 复核人：独立红队子智能体（只读）。我没有参与这次检查、结果分析和派生脚本的编写。
- 复核时间：容器里约 10:12–10:45（阅读、重算）。**读实例一段：10:13:57–10:31:21**（Asia/Singapore，UTC+8，以服务器响应头的 Date 为准：第一个 GET 02:13:57 GMT，最后一个 02:31:21 GMT），约 150 次 JupyterLab contents API 的 GET（目录列表和文件）。这段要从下一次吞吐的安静窗里去掉；第 24500 步的评测和存盘（约 10:27–10:30）落在这段里。
- 复核对象（容器 /home/claude/sync/s0835/，哈希见文末）：
  - 报告草稿 report_draft.md（第 4 节就是结果分析智能体的 analysis_a24000.md，除标题行外逐字相同）、决定条目 entry_0835.md、决定单草稿 decision_0835_draft.md、下一次提醒草稿 next_check_1245_draft.txt；
  - N = 25000 的派生：derive/out/（28 个）、MANIFEST_a25000.txt、expected_a25000.sha16、mk_a25000.log；实例 lm05b_agents/upload_a25000/。
  - 实例上这次的全部输出（lm05b_agents/ 下名字带 a24000 的 71 个文件，即 28 个脚本和 43 个输出；另有 9 个 _23000/_24000 的 json 和 gpu_read1/2_0835.txt）、runs/a800x2_anneal/metrics.jsonl 和检查点目录（只看名字、大小、修改时间）、lm05b_agents/relay_v2/ 的 relay_status.json、relay.log、anneal.log。
- 规则依据：decisions.md（122926842b943dbf，容器上传包和实例一致），尤其 12-30 02:45 第 (1) 条、06:15 第 (1)(2)(5) 条、00:55 第 (1)(4) 条、12-28 03:10 第 (2) 条（0.95 程序）、07:05 第 (2)(4a) 条、11:15 第 (3)(5) 条、12-27 22:50 第 (3) 条（QK 的加测内容）；提醒原文 /home/claude/sync/s0430/next_check_0835_sent.txt；上一次红队记录 redteam/rt_check_0430.md。
- 做法：
  - 读实例只用自己写的 rt_get / rt_ls：在页面里 fetch，method GET、cache: 'no-store'、format=base64，按原始字节算 sha256。没有调用 sh2 和 put，也没有覆盖 sh2、put、getf、JT；新变量和函数都以 rt_ 开头。没有写实例文件、没有用终端、没有起进程、没有碰 GPU、没有读检查点内容。
  - 结果分析智能体放在 /tmp/ana0835/inst 的 43 个副本，与我从实例读到的字节逐个比对，全部相同，复制到 /tmp/rt0835/inst 后在容器里用 nice 19、python3 -I 重算；其余要用的内容（训练记录、验证记录、track_a24000.json、l0gate 行、GPU 读数等）在浏览器里抽出、带哈希写回容器（训练记录表 train_recs.csv f622ab775c23f069，写回后哈希一致）。
  - 重算：验证判法和 lr/scale、吞吐分窗（逐条记录）、z-loss 和 L23 条件、heads 的 (i)(ii)(iii)、L5 h12 和 22:50 规则、小表的线和单头集合、消融表 13 行（重跑 abl_rows_a24000.py，输出逐字节相同）、磁盘估算；N = 25000 两份派生逐文件哈希和 diff。

## 结论：阻断 0 条，重要 3 条，次要 7 条

所有判定都从原始输出复现：两次评测都正常、代码两次记一笔、lr/scale 符合 1-sqrt、0.95 程序前三条判据成立、h11 按水平到线（不是描述段带进来的）、heads 无标记、L03 的 (4a) 和 11:15 贡献线都成立、其余都没触发、磁盘估算成立；N = 25000 两份派生逐字节相同，差异都是 N 带来的或规则要求的。主智能体在决定单里给的两个答案，结论本身可以辩护，但写法和做法站不住：0.95 程序第四条的读法是看了结果才定、却用在这次身上，理由“记录不是报警”也不对（重要 1）；L03 的 (4a) 加测内容不是登记的那种加测，而且新文件会在 12:45 未经红队审就跑（重要 2）。另外，“代码会回落一部分”的推断没有依据，代码源的关键事实没写进计划评估（重要 3）。

## 逐项核对

### 1. 接力、训练记录和检查点

- relay_status.json：phase anneal，message “running (configs/data/anneal_ab_B.yaml), 28612 is the last step”，warnings 为空对象（10:15:27 和 10:31:21 两次读都一样）。relay.log 285 行（修改时间 03:46:12 以来没变），WARNING、fail、“not idle” 都是 0。anneal.log 10:15 读时 180 行（08:36 是 140 行），Traceback 0、非有限值 0；唯一含 WARNING 的是第 8 行 wandb 的离线提示，另两行是 TF32 的 UserWarning，都是启动时的。
- 检查点目录：step_00023000、step_00023500 只有 model.pt（2,109,983,443 B）、meta.json、DONE；step_00024000 有 model.pt、optim.pt（2,385,648,139 B）、meta.json、DONE（DONE 修改时间 08:23:34）。与报告一致。
- 训练记录（metrics.jsonl 157 条训练记录，22890–24450）：第 24410 步 loss 2.0685、梯度 0.0522、logz 1.4476、lr/scale 0.484471、68,927 tok/s、67.388 GB；第 24050 步 loss 2.0850。与报告一致。
- l0gate：anneal.log 第 29 行（23000）h0 0.976、h4 0.712、h5 0.805、h11 0.856、h14 0.826；第 134 行（24000）h0 0.975、h4 0.705、h5 0.799、h11 0.873、**h14 0.847**（报告和条目写 0.848，次要 2）。metrics.jsonl 里另有 diag/L00_G/floor_share（24000：0.9912、0.9121、0.9883、1.0000、1.0000），是另一种探针，不是 l0gate。
- GPU：gpu_read1_0835.txt（08:36:16）、gpu_read2_0835.txt（10:05:57）和链里 4 个读数文件（08:36:39、08:38:39、09:10:22、09:45:40）都只有 290538（65,582 MiB）和 290539（66,082 MiB）。

### 2. 验证判法（02:45 第 (1) 条，06:15 第 (1) 条的读法）

- 评测记录（metrics.jsonl 三条 val，时刻按记录的 time）：23000（04:15）均值 0.9535140；23500（06:19:28）0.9498218；24000（08:23:31）0.9461602。
- 第 23500 步比第 23000 步 −0.0036922，不高于 0.95351：正常；第 24000 步比第 23500 步 −0.0036616：正常；没有升、没有“连续两次”、都不比此前最低高 0.0016、都有限。**判定成立，不报警。**
- 领域对上一次（> 0.003 记一笔）：23500 英文 +0.00097、中文 −0.00657、**代码 +0.02347**、数学 −0.00856、维基 −0.02776；24000 英文 −0.00219、中文 −0.00614、**代码 +0.00960**、数学 −0.00425、维基 −0.01533。只有代码两次都记一笔，成立。
- 对 22889（tables/stage1_val_bpb.csv 的五位小数，描述性）：均值 −0.00578、英文 +0.00716、中文 −0.01494、代码 +0.05419、数学 −0.01251、维基 −0.06281。成立。
- lr/scale：每条训练记录与 1 − sqrt((s − 22889)/5723) 的最大偏差 5e−7；23500 0.673255、24000 0.559399（0.673、0.559），24410 0.484471。成立。第 24500 步的报警线 0.94776 也对。

### 3. 第一次退火测量

- 三条链：start_a24000.log（154 B，修改时间 09:45:40，是最终版本）“chain A exit 0 09:09:19 / B 09:11:59 / C 09:45:40 / done 09:45:40”；链日志的 done 行 09:09:13、09:11:57、09:45:31。成立。
- 小表（track_a24000.json / .tsv / .log）：三行的值、R（h0 0.0825、h4 0.0475、h5 0.0835、h11 0.0225、h14 0.0185）和线（0.8675、0.9025、0.8665、0.9275、0.9315）与报告一致；A 与 ckpt 日志 agree。
- **ab6 为什么加了 h11**：脚本的规则是 KEEP_AB6 = (h0, h5) 恒在，另加“水平 ≥ 0.95 − R”的头（reach）；h11 在第 24000 步 0.9296 ≥ 0.9275，属于 reach；描述段（22889→23000）h11 是 −0.0180/千步，不可能把它带进来，added_this_check_only 为空；计入段 23000→24000 h11 +0.0084 < R，R 和线不变。**是计入的水平判据加的，符合 06:15 第 (2) 条**（描述段不更新 R，单头基线照跑）。
- **heads 的 flags 为空**：我从 heads_a24000.log 的 56 行重算：(i) g < −5 比 7671 涨得最多的是 L13 h5 +0.8 个百分点（线 5）；(ii) 没有一个头连涨三次（22000/22889/23000/24000），合计 −9.3%（L22 h8）到 +1.3%（L12 h5）；(iii) 计入段最大 L1 h15 +0.46 个百分点，描述段加计入段都 ≥ 3 的没有；L5 h12 23000→24000 −3.46 个百分点；22:50 规则两项都空。flags 应为空，flip 不跑，成立。
- 0.95 程序前三条：floorall_h0 总体 +0.0000、各领域 ≤ +0.0001，floorall5 总体 +0.0002、各领域 ≤ +0.0005（< 0.005 / < 0.01）；cfpos 40 窗口 −0.00143 ± 0.00034（−4.2 SE）；zero +0.1294 ≥ 0.0935 × 0.7 = 0.0655。都成立。第四条见第 7 节。
- 单头基线：floorall_h11 +0.0000 ± 0.0000（抬到下限 5,323 个）、zero_h11 +0.0065 ± 0.0013，zero_h0 +0.0035、zero_h5 +0.0051；posall +0.1474 ± 0.0127（169,822 对全换）。成立。
- logit6：L03 p99.9 18.581 → 19.352（+4.15%/千步 > 3%），flag 列 “extra measurement (07:05 item 4a)”；其余五层 no flag。l03p17：17/49 对 L03 全局最大的贡献 0.79 → 1.25（> 1.0），11:15 贡献线成立。值得注意：l03p17 给出的前三通道 23000 是 [117, 14, 16]、24000 是 [117, 17, 146]，qkchan 的 L03 逐通道最大也在第 117 通道（4.473 → 4.605，+3.0%）：L03 的主导通道仍是 117（见重要 2）。
- 没触发的：(4b)（计入段上界最大 L11 +3.33%）；14:40（最大涨幅 +1.10/千步、没有 > +6、最高 33.4、L11 max(q)·max(k) 11.492 → 11.752 即 +2.26%）；汇聚（水平 < 0.75，计入段最大 L15 +0.0156）；L23 pre_mlp_norm 三条（sqrt(v) 2.369e−02 对 final_norm 2.541e−02；norm 组 −40.8%/千步；100 步梯度均值最大 0.0981，窗口 (22900, 23000]）；z-loss (1)（(23700, 24000] logz 均值 1.5973，30 条；最大 100 步均值 2.2347）和 (2)（13.44）。qkall 只报告（L23 17/49 +6.8%、+5.6%/千步，占上界 0.62）。都成立。
- 消融表的行：用我核过哈希的 5 个 json 重跑 /tmp/ana0835/work/abl_rows_a24000.py（numpy legacy='1.25' 打印），输出 d9e0853f83368106，与分析智能体逐字节相同，13 行。

### 4. 吞吐分窗（报告第 3 节）

- 用 157 条训练记录逐条重算（记录覆盖它和上一条之间的时段，与某个时段重叠就算进去；22890 预热、每 100 步的低值单列）：到第 24200 步为止，安静 n 84 中位 71,627.8（报告写 71,627.5），04:30 读取 n 4 +15（p 0.50）、04:30 红队 n 2 −52（p 0.47）、05:36:13 n 1 +57、06:01:27–06:35 n 13 −51（p 0.58）、本次链 n 14 71,542.5 −85（−0.12%，p 0.03）、低值 n 13 中位 69,223.5（68,839–69,362）。**算法和窗口都复现了**。
- 但链的窗口 08:36:39–09:45:40 有约 24 条记录，表里只用了到第 24200 步（09:12:35）的 14 条，也就是两条重链同时跑的那段。用到第 24450 步的全部记录：链窗口 n 24 中位 71,565.0，−66（−0.09%，p 0.04）；其中 A+B 段 n 11 −112（−0.16%，p 0.01），链 C 单独 n 11 −47（−0.07%，p 0.25）；结果分析智能体读实例 09:44:30–09:59:53 n 6 −6（p 0.84）。结论“影响很小”不变，但“链跑的时候慢了约 0.12%”应改成分段的说法（次要 1）。

### 5. 磁盘

- 2 × 2,109,983,443 + 2,385,648,139 B = 6.152 GiB；14,939,521,024 B = 13.913 GiB；13.913 − 6.152 = 7.761 GiB。04:31→08:36 少的 4,223,115,264 B 比两个 model.pt 只多约 3 MB；08:36→10:05 只少约 2.8 MB。**估算成立**。
- 补充（不算发现）：接力的停机线按 statvfs 的 f_bavail 取整 GiB（relay_lib.py cmd_free_gb），而且 step_*.tmp 新近有改动时不读（relay_after_stage1_v2.sh 第 157–175 行），要连续两次低于 6 才停；所以存盘那一下的 7.76 GiB 本来就不会被读到；两次存盘之间最低约 11.95 GiB；退火后平均 4 个检查点再写约 2.0 GiB，约剩 9.98 GiB。

### 6. N = 25000 的派生和下一次提醒

- 容器 derive/out/ 的 28 个文件与 expected_a25000.sha16（01b55b94903d0a2c）和 MANIFEST_a25000.txt（b61b79d8f55749d2）一致；实例 upload_a25000/out/ 的 28 个文件我逐个按字节算了哈希，与容器的完全相同；实例的 expected.sha16 = actual.sha16 = 01b55b94903d0a2c，MANIFEST_instance.txt = b61b79d8f55749d2，mk_run.log = mk_a25000.log（bd764a062057b9b6）。lm05b_agents/ 里还没有 check_a25000_* 文件（决定单第 (3) 条要放）。另外实例 lm05b_agents/ 的 28 个 check_a24000_* 与容器 s0430/derive/out/ 逐个哈希相同。
- 与 N = 24000 那套逐文件 diff：23 个单脚本只差第一行时刻和标签，以及 N、P、H、步数、输出名（gain23 的步数、b095 的 S 和 12 个标签、logitsplit 和 sink20 的输出名、track 的 N/P/H/L/PL/PR/ROWS/NEW、heads 的 FS/AS/缓存）。不只是替换的、都由规则决定的结构差异：链 A 去掉 l23p17（00:55 第 (4) 条和 06:15 第 (2) 条：只在 24000 跑一次）；diag3 只跑 N（24000 的 floor_all 已在）；链 A 的输入检查从 22:40 的文件换成 track_a24000.json；cfpos 比 24000 和 25000；heads 的 AS 是 22889/23000/24000/25000，23000 的 A 取自 a_cache_a24000.json（23000 在 25000 存盘时被删）；链 C 的输入不再有 23000 的检查点。没有任何脚本再读 step_00023000/23500。小表脚本 25000 时读 track_a24000.json、比 P = 24000 重测的值，并只把 24000→25000 当计入段；汇聚和 heads (iii) 的“连续两次”、单头“千步涨幅更大”第一次能判（两段计入）。这些应写进报告的 @@DERIVE25@@（次要 6）。
- 提醒草稿 next_check_1245_draft.txt：时刻（24500 约 10:27、25000 约 12:30、26000 约 16:35、25000 在 27000 存盘时删、约 20:40）、报警线 0.94776、lr/scale 0.469 / 0.393（1-sqrt 0.469438、0.392659）、检查点、链的启动方式都对；缺的见次要 5，(4a) 那一步见重要 2。

### 7. 主智能体给的两个答案

**(a) 0.95 程序第四条的读法（决定单第 (1) 条）。** 规则：03:10 第 (2) 条 “… and the val rule normal -> record only; otherwise options for the user's approval”，00:55 第 (1) 条 “the validation criterion by the rule of (2)”。02:45 第 (1) 条把均值分三档：不高于上一次是 normal，高 ≤ 0.0016 是 recorded（下次再看），更高是 alarm；领域只有一句 “recorded and that domain looked at”。
- 按字面，只有均值的判定叫 normal，领域记录不改变这次评测的判定；阶段 1 用 0.95 程序时（21000、22000、22889），“val rule normal” 也是均值规则的那一档。所以“按均值判”这个结论可以辩护。
- 但有三处站不住：
  1. 理由写成 “a domain record is a record, not an alarm”。第四条要的是 normal，不是“没报警”；按 02:45 自己的分档，均值“记一笔”那一档就不是 normal（相当于阶段 1 的 hourly 档）。照这句话的逻辑，均值记一笔也能过第四条，这和 03:10 的原文矛盾。
  2. 读法是看到 23500、24000 的结果后才定的，而第 24000 步这次的结果正取决于它（按严的读法第四条不满足，要给用户出方案）。06:15 第 (1) 条的读法是“看了 23000、在任何后续评测之前”定的，只用于以后；这次写 “fixed here before any later eval”，实际却用在已经看到的这次上。阶段 1 也没有先例：那三次都写着 “domains … all below their lines”，从没遇到过领域记录。
  3. 两种读法的代价不对称：严的读法只意味着把登记的选项（退火 z-loss 1e−4 → 1e−5，或接受）告诉用户、由用户定，不改任何东西。
- 我的判断：结论（以后按均值判）可以登记，但这次应把两种读法都告诉用户，并写明是看了结果才定的（重要 1）。

**(b) L03 的 (4a) 加测（决定单第 (2) 条）。** 规则：07:05 第 (4a) 条 flag → extra measurement；06:15 第 (2) 条 “a logit6 flag gets its extra measurement decided then, as a new file”；00:55 第 (1) 条 派生文件 “are written as new files at an earlier check and reviewed by its red team”，并停掉 l03p16、l03c117 这两个常设跟进；12-27 22:50 第 (3) 条登记的 QK 加测内容是 “per-head max logit, head-max mean, p99.9 on the 20 sequences, the dominant channel, separator use”；阶段 1 时 L03 的加测是 16/48 和第 117 通道的分解（06:40 的链 F），之后是三部分分解。
- 决定单定的是 12:45 时另跑一次 logit6（24000, 24500）。它只给 per-head max、head-max mean、p99.9 加一个 500 步的时间点，没有量登记内容里的“主导通道”和“分隔符的使用”；而这次的输出显示主导通道仍是 117。
- 提醒草稿第 4 步写的是“新写一个只跑 logit6 的文件”在 12:45 当场写、当场跑：它不会经过任何一次红队的事前审查，与 00:55 第 (1) 条不符。
- 我的判断：做加测、只用 CPU，方向没问题；但内容和流程都要改（重要 2）。

### 8. 计划能否达到目标（英文、代码）

- 英文：退火按步数走了 19.4%（1111/5723），按学习率积分已用掉 41%；平均比阶段 1 末低 0.0058，英文仍高 +0.0072，只有一次 500 步的回落（−0.0022）。报告的写法（B 臂外推约 0.58%，要退火后在 201 篇上实测，英文比重 0.165 是主要风险）与 06:15 第 (4) 条一致，可以；建议加一句“按学习率积分已用掉约四成”。
- 代码：见重要 3。

## 发现

### 阻断

无。

### 重要

**重要 1：0.95 程序第四条的读法是看了结果才定的，理由也不对。**
- 证据：第 7(a) 节；decision_0835_draft.md 第 (1) 条 “a domain record is a record, not an alarm; … fixed here before any later eval”；报告第 4.1 节最后一条（分析智能体已经指出）；03:10 第 (2) 条原文；阶段 1 三次 0.95 程序的验证都是 “domains … all below their lines”。
- 建议改法：
  - 决定单第 (1) 条把读法写清楚，并写明是看到 23500、24000 后定的：从 24500 起，第四条的 “normal” 就是均值的那一档（不高于上一次）；均值高 ≤ 0.0016 是“记一笔”，不算 normal；领域记录不改变均值的判定。
  - 第 24000 步这次：在给用户的回复和报告摘要里把两种读法都写出来。按均值，四条都满足，只记录；把代码记录也算进去，第四条不满足，登记的选项是退火 z-loss 1e−4 → 1e−5 或接受。推荐接受，理由：代码的上升跟着配比的代码源走，与第 0 层无关（h0 0.9811 → 0.9815，floorall_h0 +0.0000，置 0 的代价反而升）。由用户决定，不改训练。
  - 删掉 “a record, not an alarm” 这句。

**重要 2：L03 的 (4a) 加测内容不是登记的那种，新文件会在 12:45 未经红队审就跑。**
- 证据：第 7(b) 节；l03p17_a24000.log（主导通道 117）、qkchan_a24000.log（L03 逐通道最大在 117，+3.0%）；next_check_1245_draft.txt 第 4 步；00:55 第 (1) 条；12-27 22:50 第 (3) 条；decisions.md 第 170–174 行（12-29 06:40 至 14:50 的做法）。
- 建议改法（任选其一，都在这次就定下文件和命令）：
  - (i) 这次就写一个新文件，比如 check_a25000_l03x.sh（只用 CPU、CUDA_VISIBLE_DEVICES 置空、nice 19、3 线程、set -C、输出存在就退出）。它只用已审过的脚本、换参数：
    - nice -n 19 python3 check_a25000_l23.py 3 16 24000 25000 > l03p16_a25000.log（上界对 16/48 的分解；l23 脚本不写别的文件）；
    - nice -n 19 python3 check_a25000_logit6.py 24000 24500 > logit6_l03x_a25000.log（写 logit6_24000_24500.json，与链里的 logit6_24000_25000.json 不重名）。
    - 写好后算哈希、交红队看（可以是这次红队的补充一节），再放上实例。
  - (ii) 第 117 通道的分解（阶段 1 的 check_2155_l03.py 3 117，要加路径映射）是新代码，这次来不及审的话，放进 N = 26000 那套，由 12:45 的红队审。
  - 决定单里写明：这些是这一次 flag 的加测，只跑一次；l03p16、l03c117 作为每次的常设跟进仍停（00:55 第 (1) 条）。提醒第 4 步相应改成“跑已放好的 check_a25000_l03x.sh（哈希 …）”，不要“新写”。

**重要 3：“代码会回落一部分”没有依据，代码源的关键事实没写进计划评估。**
- 证据：
  - 决定单第 (1) 条 “the 400-step arm B ended at +0.0009 against 22889, so a partial fall is expected as the LR keeps falling”；报告第 2 节同样的推断，以及“代码在升，原因是退火换了代码源：code_anneal 的训练 loss 只有约 0.8 nats/token”（写成确定；报告第 4.5 节又说“只是可能的原因，没有核实”）。
  - 实例 data/tok/code_anneal/meta.json：来源是 algorithmic_corpus、synthetic_code_snippet、synthetic_qa（合成代码），1,383,178,534 token，没有 val 切分；configs/data/anneal_ab_B.yaml 写明整段退火读 1.00 遍，不重复。阶段 1 的 code 是 parquet 代码数据，有 2,612,513 token 的 val。
  - 按数据源的训练 loss：code_hq 22901 1.133 → 23001 0.809 → 23401 起 0.56–0.63（24001 0.575、24401 0.573），而第 24000 步验证的代码 loss 是 2.9165 nats/token。
  - 学习率积分：若 B 臂是 400 步内按 1-sqrt 降到 0，它的积分约 133 步当量；退火到第 24000 步已用 785，全程 1908（是臂的 5.9 倍和 14.3 倍）。所以 B 臂收尾时的 +0.0009 推不出退火末尾的值。按学习率积分归一后，代码的涨幅从每单位 6.2e−5 降到 3.1e−5：是在趋近新的平衡，不是回落的迹象。
- 建议改法：
  - 决定单和报告删掉 “so a partial fall is expected”，改成：“在减速（按学习率积分归一后减半），会不会回落不知道”。
  - 第 2 节写成“很可能是因为退火的代码源换成了合成代码（…），与验证集的自然代码分布不同；没有单独核实”，数字改成 0.56–0.63。
  - “计划能否达到目标”里写明：第 24000 步代码已比阶段 1 末高 0.054（+5.8%），而退火还剩约六成学习率积分。在退火结束前先定下口径 (c) 里代码那一半用哪套代码文档、对照谁比，免得看了结果再挑。决定单第 (5) 条（下一轮退火掺回阶段 1 的代码源）保留。

### 次要

**次要 1：吞吐表的链窗口只用到第 24200 步。**
- 证据：第 4 节。安静中位按记录是 71,627.8，不是 71,627.5（差值都不变）。
- 建议：用到窗口结束的全部记录重算，分成 A+B 段（−0.16%，p 0.01）和链 C 单独（−0.07%，p 0.25），全窗口 −0.09%（n 24，p 0.04）。摘要和改进建议第 4 条相应改成“两条重链同时跑时约 −0.16%，单条约 −0.07%”。

**次要 2：l0gate 的 h14 第 24000 步应为 0.847。**
- 证据：anneal.log 第 134 行 “[l0gate] step 24000 at floor: … h14 0.847”；报告第 1 节的表和 entry_0835.md 写 0.848。
- 建议：改成 0.847；在提醒里注明 l0gate 取自 anneal.log 的 [l0gate] 行，不是 metrics.jsonl 的 diag/L00_G/floor_share（那是另一种探针，第 24000 步 h11、h14 都是 1.0000，容易混）。

**次要 3：插进来的第 4 节编号、交叉引用和舍入口径。**
- 证据：
  - 第 4 节内部的标题是“### 1.”到“### 5.”，而文中的“第 4.1 节”“第 3.1 节”指的是这些小节里的条目，放进报告后和报告自己的第 1–6 节混在一起。
  - 舍入口径不一：中文 23500 对 23000，第 2 节和条目写 −0.00658，第 4.1 节写 −0.00657（精确值 −0.006574）；24000 对 23500 是 −0.00613 和 −0.00614（精确值 −0.006139）；维基对 22889 是 −0.06281 和 −0.06282。
  - 第 24000 步评测记录的时刻是 08:23:31（训练记录 08:21:57，DONE 08:23:34），报告和条目写 08:20。
- 建议：第 4 节标题改成 4.1–4.5，交叉引用跟着改；差值统一用精确值的四舍五入；时刻写 08:23。

**次要 4：消融表 13 行的脚本只在 /tmp。**
- 证据：abl_rows_a24000.py（fb1763f8eedbcc1f）和 mk_a24000b.sh（73c59505c753cf64）只在 /tmp/ana0835/work，会随容器消失；22:40 的 abl_rows_2240.py 在上传包 agents/ 里。我重跑的输出与它逐字节相同（d9e0853f83368106）。
- 建议：两个文件复制进上传包 agents/，在决定条目里记哈希。

**次要 5：12:45 提醒草稿要补几处。**
- 建议：
  - 第 4 步写进 0.95 程序第四条的读法（照重要 1 定下的写法）。
  - 第 3 步注明 l0gate 的来源（次要 2）。
  - 第 4 步注明：这次第一次能判汇聚和 heads (iii) 的“连续两次”以及单头“千步涨幅更大”（23000→24000、24000→25000 两段都计入）；heads (ii) 用 22889/23000/24000/25000。
  - @@AGENT_WINDOWS@@ 填 09:44:30–09:59:53（结果分析）和 10:13:57–10:31:21（红队）。
  - (4a) 那一步照重要 2 改。

**次要 6：报告的 @@DERIVE25@@ 要写出结构上的差异。**
- 证据：第 6 节。
- 建议：除了“28 个文件两份逐字节相同、MANIFEST b61b79d8f55749d2”，再写一句：l23p17 不再跑，diag3 只跑 25000，链的输入改读 track_a24000.json 和 a_cache_a24000.json，heads 的 A 取 22889/23000/24000/25000（23000 取自缓存），cfpos 比 24000 和 25000；没有脚本再读 23000、23500 的检查点。链 C 的输入列表里 step_00024000/model.pt 出现两次，不影响。

**次要 7：条目和决定单在 (4a) 上前后不一。**
- 证据：entry_0835.md 写 “(4a) extra measurement, content not yet decided (06:15 item 2)”，决定单第 (2) 条已经定了。
- 建议：条目改成“content decided in the decision below”，或者两处都按重要 2 的最终写法。

## 其他观察（不算发现）

- getf 的缓存问题是真的：我全部用 cache: 'no-store'，start_a24000.log 读到的是 154 B、修改时间 09:45:40 的最终版本，与分析智能体的副本相同。决定单第 (4) 条的写法可以。
- 第 0 层 h0 的 A_log 第 24000 步与第 23000 步逐位相同（ckpt_a24000.log：6.470259189605713，A 在上限附近；分析说与 22889、22000 也相同），l0gate 和 floor2 的 h0 也几乎不动。这支持重要 1 里“代码上升与第 0 层无关”的说法。
- 代码之外，按数据源的训练 loss 都正常：英文 2.38–2.51、中文 3.21–3.46（在降）、数学 1.55–1.84、维基 2.19–2.54。
- 退火结束时刻：按 71.6k tok/s，加上评测和存盘约 12-31 03:25–03:30，报告的“约 03:25”可以。

## 占位符的建议（主智能体自行取用）

- @@REDTEAM@@（报告开头），例如：
  红队（独立子智能体，只用不走缓存的 contents API GET 读实例，10:13:57–10:31:21，不写文件、不用终端、不碰 GPU）复核了整次检查和 N = 25000 的派生。报告里的数都从原始输出复现：两次评测正常、代码两次记一笔、lr/scale 符合 1-sqrt、heads 无标记、h11 按水平到线、L03 的 (4a) 和 11:15 线成立、磁盘最低约 7.76 GiB；消融表 13 行重跑逐字节相同；N = 25000 两份派生逐字节相同，差异都是 N 带来的或规则要求的。没有阻断。重要 3 条：0.95 程序第四条的读法是看了结果才定的，这次两种读法都告诉你；L03 的加测改成登记的内容，并在这次审过再放；“代码会回落”的推断撤回，并写明退火的代码源是合成代码。次要 7 条，已改。
- 决定单里红队那一句（@@RT@@），例如：
  The 08:35 red team (redteam/rt_check_0835.md; read-only no-store GETs 10:13:57-10:31:21, left out of the next quiet throughput window) recomputed every verdict from the raw outputs (the two evals and the code records, lr/scale, the throughput windows record by record, the small table, the single-head set, heads (i)-(iii), the 0.95 criteria, z-loss and L23 conditions, the 13 ablation rows byte for byte, the disk estimate) and checked both N = 25000 copies byte for byte. It found 0 blocking, 3 important and 7 minor issues: the 0.95 procedure's validation reading was fixed after 23500 and 24000 were seen and its 'not an alarm' argument confuses 'normal' with 'no alarm' (both readings go to the user for 24000); the L03 (4a) extra measurement lacked the registered dominant-channel content and its new file would have run unreviewed; the 'partial fall' of code was not supported by arm B (about 133 LR-weighted steps against 785 by 24000) and the anneal's code source is synthetic. All are adopted below, in the report and in the next reminder.
- 决定单第 (1) 条后半的建议写法：
  … code is recorded at both and looked at in every check; it rose 0.02347 and then 0.00960, slowing also per unit of LR (6.2e-5 and 3.1e-5 per LR-weighted step); arm B's +0.0009 at 23289 (about 133 LR-weighted steps, against 785 by 24000 and 1908 at the end) does not predict the anneal's end, so whether code falls back is unknown; the anneal's code source code_anneal is synthetic (algorithmic_corpus, synthetic_code_snippet, synthetic_qa; 1.38B tokens read once; train loss 0.56-0.63 against a code val loss of 2.92 nats/token), a likely but unverified cause. The 0.95 procedure's validation criterion (03:10 item (2) 'the val rule normal') is read, from 24500 on, as the mean's verdict: not higher than the previous eval is normal, a mean higher by up to 0.0016 is recorded and not normal, a domain record does not change the verdict; this reading was fixed after 23500 and 24000 were seen, so for 24000 the user is told both readings: by the mean all four criteria hold (record only); counting the code record the fourth fails and the registered options are the anneal z-loss 1e-4 -> 1e-5 or accepting it; the recommendation is to accept (layer 0 is unchanged: h0 0.9811 -> 0.9815, floorall_h0 +0.0000), and nothing changes unless the user chooses.
- 决定单第 (2) 条里 (4a) 那一段的建议写法：
  … its extra measurement, decided now (06:15 item (2)) in the registered content of a QK extra measurement (12-27 22:50 item (3)): L03's dominant channel is still 117 (l03p17 top 3 [117, 17, 146]; per-channel max at ch 117 +3.0%); at the 12:45 check, after the derived chains, check_a25000_l03x.sh (written and reviewed at this check, sha256 …) runs only reviewed scripts with new arguments: check_a25000_l23.py 3 16 24000 25000 (the bound pair 16/48) and check_a25000_logit6.py 24000 24500 (500-step spacing, judged per 1000 steps); the channel-117 decomposition (check_2155_l03.py 3 117 with the path map) is derived into the N = 26000 set and reviewed at 12:45; CPU only, nice 19, 3 threads, noclobber; these run once for this flag, and l03p16 and l03c117 as standing follow-ups stay stopped (00:55 item (1)).
- @@AGENT_WINDOWS@@（提醒第 3 步）：结果分析 09:44:30–09:59:53，红队 10:13:57–10:31:21。

## 核对过的哈希（sha256 前 16 位）

容器（复核开始时与结束时相同；修改时间都在 10:12:27 之前）：

| 文件 | sha256[:16] |
|---|---|
| sync/s0835/report_draft.md | 24980c289781717c |
| sync/s0835/analysis_a24000.md | fbfe145b0f6e2f9f |
| sync/s0835/entry_0835.md | c22fc028615cf891 |
| sync/s0835/decision_0835_draft.md | 446ac57d4c8cd067 |
| sync/s0835/next_check_1245_draft.txt | 9af89bc37a19579a |
| sync/s0835/rt_brief_0835.md | 0341f46a5b85cc2e |
| sync/s0835/derive/MANIFEST_a25000.txt | b61b79d8f55749d2 |
| sync/s0835/derive/expected_a25000.sha16 | 01b55b94903d0a2c |
| sync/s0835/derive/mk_a25000.log | bd764a062057b9b6 |
| sync/s0430/derive/mk_anneal.py | 616d3caaa20edb12 |
| sync/s0430/derive/MANIFEST.txt | ccda9a2ef3a6c8bf |
| sync/s0430/next_check_0835_sent.txt | 052e91a75e65a795 |
| upload_pkg …/agents/decisions.md | 122926842b943dbf |
| upload_pkg …/tables/stage1_val_bpb.csv | ca909eac2aeb4384 |
| /tmp/ana0835/work/abl_rows_a24000.py | fb1763f8eedbcc1f |
| /tmp/ana0835/work/mk_a24000b.sh | 73c59505c753cf64 |
| /tmp/ana0835/work/abl_rows_a24000.out（= 我重跑的输出） | d9e0853f83368106 |
| /tmp/rt0835/train_recs.csv（训练记录抽取，与浏览器里算的一致） | f622ab775c23f069 |

实例（10:13:57–10:31:21 读，按原始字节）：

| 文件 | 大小 B | sha256[:16] |
|---|---|---|
| lm05b_agents/decisions.md | 316,295 | 122926842b943dbf |
| runs/a800x2_anneal/metrics.jsonl（10:14:32 读，之后还在增长） | 212,451 | 4a43127249766b20 |
| runs/a800x2_anneal/config.json | 4,362 | 1e3241f50b139ef1 |
| lm05b/configs/train/a800x2_anneal.yaml | 1,882 | c8ba592c3156aaba |
| lm05b/configs/data/anneal_ab_B.yaml | — | 0a5db72f26513ddb |
| relay_v2/relay_status.json | 24,420 | 1a412d626e10084b |
| relay_v2/relay.log | 22,733 | 7df0a686acbe0895 |
| relay_v2/anneal.log（10:15:27 读） | 14,966 | f11598525c6355e4 |
| relay_v2/relay.env | 2,503 | fe9626730772e1cb |
| relay_v2/relay_lib.py | 47,171 | c0e787d8d6bd68e5 |
| relay_v2/relay_after_stage1_v2.sh | 32,529 | 46ddc8bf430e3f89 |
| gpu_read1_0835.txt / gpu_read2_0835.txt | 45 / 45 | 1ea436dc5e3b3020 / 517d618c11a072bb |
| gpu_before / after2m / longest / end_a24000.txt | | aae63f48b0603d71 / b9e6310b85097a59 / 1a053f113ce620ee / b7692ebad9a1759d |
| start_a24000.log | 154 | 75fd93732d999faf |
| chainA / chainB / chainC_a24000.log | | f77a3028393d8ca6 / 7f04aaadbde19b42 / bca5111e8388f37b |
| track_a24000.json / .tsv / .log | | c4b8c26ae61b427b / aa7c1d481cd9398a / 4520381fcce1ff5e |
| ab6_a24000_vars.txt / b095_a24000.txt | | ee1fe70ebb3c4b60 / cfcb026181f6bcb6 |
| heads_a24000.log / heads_a24000_flags.txt（空） | | b45855ecf11670ad / e3b0c44298fc1c14 |
| logit6_a24000.log / l03p17_a24000.log | | cc80648bd4480638 / f7007270131f4d5c |
| ckpt / floor2 / qkchan2 / qkchan / qkall / qkpair _a24000.log | | 26f2388e20dbb383 / 20783e6ecaa7b5c7 / 8f805ffad2fcc374 / 7f8128496ed39e3f / 3ca31039ec294df5 / 863b880a936f04ee |
| ablate3 / ablate4 / ablate5 / ablate6 / ablate6_b095 _a24000.log / cfpos_a24000.log | | 505af428ae204039 / 6d14b2697a1ebb47 / a09fce6cb34f676c / 0d6439f21d67f885 / d321dc8400aec947 / 5d28ff6c7e22444f |
| ablate3_24000 / ablate4v2_24000_cf-pos / ablate5_24000_… / ablate6_24000_…h11 / ablate6_24000_posall .json | | 349a32fe5b5fac27 / a4021a3fd164706e / a511aa7eb6606084 / 8f442a90de5c6110 / fe844db6a74ac14e |
| ext_a24000.log / sink20_a24000.log / extsum_a24000.log | 11,134 / 2,110 / 1,058 | 6a98fe8efeb64472 / 3626e61694cea8b4 / c41865016361e19e |
| upload_a24000/expected.sha16 = actual.sha16 | 1,138 | 28fb91812ef2dfa1 |
| upload_a25000/expected.sha16 = actual.sha16 | 1,138 | 01b55b94903d0a2c |
| upload_a25000/MANIFEST_instance.txt / mk_run.log | 2,583 / 2,597 | b61b79d8f55749d2 / bd764a062057b9b6 |
| upload_a25000/out/ 28 个、lm05b_agents/check_a24000_* 28 个 | | 逐个与容器两套相同（见第 6 节） |

## 补充复核（主智能体采纳之后，10:50–11:00）

- 复核时间：容器里约 10:50–11:00。**读实例一段：10:53:58–10:55:58**（Asia/Singapore，以响应头的 Date 为准：02:53:58 和 02:55:58 GMT），约 45 次 GET，做法和约束同上（只用 rt_get / rt_ls，cache: 'no-store'，按原始字节算哈希；没有调用 sh2、put，没有覆盖 JT，没写实例文件，没碰 GPU）。
- 复核对象：
  - 新文件 /home/claude/sync/s0835/l03x/check_a25000_l03x.sh（3,455 B，3ae09cb1c334462e，bash -n 通过）；
  - 改过的 decision_0835_draft.md（c27c75fdbe8b4d4e）、entry_0835.md（201caecc1bd2e50f）、report_draft.md（7df8bcd1e04e91bd，对照 report_draft_pre_rt.md 和 fix_report_0835.py 9a649486d753e37b）、next_check_1245_draft.txt（ec1abe9abd3387a3，对照 next_check_1245_draft_pre_rt.txt）；
  - 主智能体 10:40–10:43 的读数、10:42:20 的放置，以及上传包 agents/ 里新复制的三个文件。

### 结论：阻断 0 条，重要 0 条，次要 3 条

前一节的 3 条重要和 7 条次要都照建议落实了，写法和数都对。新文件可以放上实例，但建议先补一个守卫（次要 S1）：启动脚本超时后也会写 done 行，这时链可能还在跑。

### 逐项核对

**1. check_a25000_l03x.sh**
- 守卫：
  - 输出存在就退出：五个输出都查了，外加启动命令里的 set -C 管 l03x_a25000.log。
  - 输入缺就退出：查了 24000、24500、25000 的 model.pt，两个脚本和 start_a25000.log。
  - 两个脚本的哈希：515d22593f62e476、ea16e97eab38f1e3，与 MANIFEST_a25000.txt 一致；实例 lm05b_agents/ 里放好的也是这两个值。
  - v3.1 代码的四个哈希：与 check_a25000_start.sh 第 23 行逐字相同。
  - 以上这些都对。唯一的缺口在“链跑完”的判断（次要 S1）。
- 输出名：l03p16_a25000.log、logit6_l03x_a25000.log、logit6_24000_24500.json、gpu_before/end_l03x_a25000.txt。logit6 的 json 名由参数拼成（logit6_%s.json），与链 A 的 logit6_24000_25000.json 不撞；l23 脚本只往 stdout 印、不写文件。10:55 实例上这些名字都还不存在；N = 26000 那套用的是 25000/25500/26000，也不会撞。
- 检查点：l03x 约 14:00 跑时要用 24000、24500、25000。24000 在第 26000 步存盘时删（约 16:35），24500 在 26500 时删（约 18:40），25000 在 27000 时删（约 20:40），所以都在；万一拖到 16:35 以后，输入守卫会拒绝启动。
- 资源：两个脚本按顺序跑，只用 CPU（CUDA_VISIBLE_DEVICES 置空、nice 19、3 线程），一次一个。命令行里没有 -m lm05b.train 或 run_train.sh；sha256sum 那一步的命令行是 “sha256sum train.py”，不含 lm05b，接力按 lm05b.train 找 worker 不会误中。
- 实例上的状态：10:52:16 已在 upload_a25000/l03x/ 暂存了一份（3,455 B，3ae09cb1c334462e，与容器相同）；lm05b_agents/ 里还没有 check_a25000_l03x.sh，与“审完再放”一致。

**2. 改过的草稿**
- 决定单第 (1)(2)(3)(5)(6) 条照建议写法改了，事实都核对过：
  - 学习率积分：按 (a, b] 求和，22889→24000 是 784.4，全程 1907.2，400 步的臂 132.8，24000→24500 是 256.5；所以 0.00277 / 256.5 = 1.1e−5。
  - 第 25000 步的报警线 0.94354（= 0.941938 + 0.0016）。
  - h0 的 A_log 在 22000、22889、23000、24000 逐位相同：ckpt_2240.log 第 5 行和 ckpt_a24000.log 两处都写着，值是 6.470259189605713。
  - 其余数与前一节一致。
- 条目：h14 0.847、08:23:31、舍入、第四条两种读法、(4a) 的写法、晚读的数都对。小处见次要 S3。
- 报告：
  - 第 4 节已改成 4.1–4.5，交叉引用相应改了；舍入、时刻、l0gate 来源、代码一段、吞吐表、@@DERIVE25@@ 都按建议改了。
  - 第 24500 步对 22889 是：平均 −0.01001、英文 +0.00427、代码 +0.05696（用 22:40 记的完整值算）。
  - 学习率积分到第 24500 步用掉 54.6%（报告写 55%）。都对。
- 提醒：第 2、3、4、6、8、9 步的补充都对；第 4 步“链跑完”的写法见次要 S1。

**3. 主智能体新做的**
- 第 24500 步评测（time 1798597657.307，10:27:37）：
  - 平均 0.9419381408，对 24000 −0.0042220，正常；
  - 各领域：英文 0.8518151（−0.00289）、中文 1.0363816（−0.00521）、代码 0.9908670（+0.00277，< 0.003，不记）、数学 0.7364733（−0.00521）、维基 1.0941537（−0.01056）。都对。
  - 第 24550 步：loss 2.0887，71,528.67 tok/s，lr/scale 0.461268（1-sqrt）。
- 检查点：23000、23500、24000 只有 model.pt；24500 有 model.pt 和 optim.pt，DONE 在 10:27:40。
- 接力：relay.log 仍是 285 行（7df0a686acbe0895）；anneal.log 10:54 为 197 行，0 Traceback、0 非有限值；phase anneal，warnings 为空。
- GPU：gpu_read3_0835.txt（69 B，2ff65f87101f5962）的内容是 “# 2026-12-30 10:41:17 read3 0835”，后面只有 290538（65,582 MiB）和 290539（66,082 MiB）。
- 数据盘：14,936,580,096 − 12,826,279,936 = 2,110,300,160 B，即一个 model.pt 加约 0.3 MB；12,826,279,936 B 合 11.945 GiB，再减下一次存盘那一下的 4.187 GiB，约 7.76 GiB，估计仍成立。
- 放置：lm05b_agents/ 里 28 个 check_a25000_* 的修改时间都是 10:42:20，我逐个按字节算的哈希与 expected_a25000.sha16 全部相同；placed.sha16 与 expected.sha16 逐字相同（01b55b94903d0a2c）。名字带 a24000、_24000、_23000 的 81 个文件，修改时间与 10:13 第一次读时相同，说明放置没有动到别的文件。
- 吞吐：A+B n 11 −109（−0.15%，p 0.01）、链 C 单独 n 11 −44（−0.06%，p 0.26）、整个链时段 n 24 −63（−0.09%，p 0.04）、低值到 24450 n 16 中位 69,200，与我按安静 n 84 重算的一致。安静的口径见次要 S3。
- 上传包 agents/：abl_rows_a24000.py fb1763f8eedbcc1f、mk_a24000b.sh 73c59505c753cf64、abl_rows_a24000.out d9e0853f83368106，都在，哈希对。

### 次要

**S1：l03x 判断“链跑完”的守卫不够，建议放上实例之前改。**
- 证据：
  - check_a25000_start.sh 第 50–54 行：链跑满 180 分钟时，会印 “still running after 180 minutes: …”，然后 break，接着写 gpu_end 和 done 行，退出；而这时链还在后台跑。
  - check_a25000_l03x.sh 只查 grep -q '^done' start_a25000.log。超时的情况下它会和还在跑的链同时跑，可能三项重任务同时跑，违反 00:55 第 (1) 条“最多两项重任务”。正常情况下（24000 那次 69 分钟）不会发生。
- 建议：
  - 在 done 检查后加一行：if grep -q 'still running after' start_a25000.log || pgrep -f 'check_a25000_(chain[ABC]\.sh|[a-z0-9]+\.py)' > /dev/null; then echo "the N = 25000 chains are still running: not started"; exit 1; fi（运行到这里时 l03x 自己还没起 python，不会匹配到自己）。
  - 提醒第 4 步写成“start_a25000.log 有 done 行、没有 still running 行，且没有 check_a25000_ 的进程”。
  - 改了以后哈希会变。新版本请另放一个新名字或新目录暂存，比如 upload_a25000/l03x_v2/，不要覆盖已暂存的那份；决定单的 @@L03X_SHA@@ 填新哈希。

**S2：l03x 文件头的说明说多了（可选）。**
- 证据：文件头第 3–4 行说它的内容就是登记的 QK 加测内容，包括“the dominant channel and separator use”。但主导通道 117 的分解在 N = 26000 那套里；这个文件只给 16/48 对（它在分隔符处的占比和前几个通道）和 24500 的时间点。
- 建议：改成 “part of the registered content …; the channel-117 decomposition follows in the N = 26000 set”。可以和 S1 一起改。
- 另：链里 logit6 (24000, 25000) 和 l03x 的 logit6 (24000, 24500) 都会重算第 24000 步的值，两次应完全相同，结果分析时可以顺手核一下。

**S3：安静窗的口径和一个缺的哈希。**
- 证据：
  - 条目和决定单写本检查自己的读取是 08:36:04–10:06。照这个口径，用到第 24450 步的记录，24430、24440、24450 三条（10:06:32–10:13:51）也是安静的：安静应为 n 87、中位 71,630.4，差值是 A+B −112、链 C −46、整个链时段 −65。现在写的 n 84、71,627.8，其实是到第 24200 步为止的安静记录。结论不变。
  - 条目里 gpu_read3_0835.txt 没写哈希。
- 建议：
  - 要么把自己的读取写到 10:13:51（如果 10:06 以后确实还在读实例），要么改成 n 87、71,630.4 和相应的差值。
  - 条目补上 gpu_read3_0835.txt 2ff65f87101f5962。
  - 另：条目里第 23500 步还写 06:20，可以统一成 06:19:28（与 24000 的 08:23:31 一样精度）。很小，可不改。

### 占位符的补充建议

- @@RT2@@：10:53:58–10:55:58。
- @@REDTEAM@@ 和 @@RT@@ 照前一节的写法；条数之后加一句，例如：

  补充复核（10:53:58–10:55:58）确认 3 条重要和 7 条次要都已落实；L03 加测文件 check_a25000_l03x.sh 审过，补上“链确实已结束”的守卫后放上实例；另有 2 条小的写法问题。

  英文：

  A follow-up review (read-only GETs 10:53:58-10:55:58) found the 3 important and 7 minor findings adopted as suggested and passed check_a25000_l03x.sh after one added guard (the launcher writes its done line also after its 180-minute timeout, so the wrapper also refuses while 'still running after' is in start_a25000.log or a check_a25000_ process is alive), with 2 minor wording points.

### 这一节核对过的哈希（sha256 前 16 位）

| 文件 | sha256[:16] |
|---|---|
| sync/s0835/l03x/check_a25000_l03x.sh（= 实例 upload_a25000/l03x/ 的暂存） | 3ae09cb1c334462e |
| sync/s0835/decision_0835_draft.md | c27c75fdbe8b4d4e |
| sync/s0835/entry_0835.md | 201caecc1bd2e50f |
| sync/s0835/report_draft.md | 7df8bcd1e04e91bd |
| sync/s0835/next_check_1245_draft.txt | ec1abe9abd3387a3 |
| sync/s0835/fix_report_0835.py | 9a649486d753e37b |
| 实例 lm05b_agents/check_a25000_*（28 个） | 与 expected_a25000.sha16 逐个相同 |
| 实例 upload_a25000/placed.sha16 = expected.sha16 | 01b55b94903d0a2c |
| 实例 lm05b_agents/gpu_read3_0835.txt | 2ff65f87101f5962 |
| 实例 relay_v2/relay.log（10:54） | 7df0a686acbe0895 |
| 实例 runs/a800x2_anneal/metrics.jsonl（10:54:34 读，232,091 B，还在增长） | 2bb6d82ea5c476eb |
| 上传包 agents/abl_rows_a24000.py / mk_a24000b.sh / abl_rows_a24000.out | fb1763f8eedbcc1f / 73c59505c753cf64 / d9e0853f83368106 |

## 第 2 版确认（11:00–11:05）

- 读实例：**11:02:30–11:02:31**（Asia/Singapore，以响应头 Date 为准：03:02:30、03:02:31 GMT），4 次不走缓存的 GET，约束同上。
- 结论：第 2 版可以放进 lm05b_agents。阻断 0、重要 0、次要 0；下面有一条可选的说明。@@L03X_SHA@@ 填 81640d0d5fdee047。

**核对**
- 容器 l03x_v2/check_a25000_l03x.sh：4,103 B，81640d0d5fdee047，bash -n 通过。l03x_v1_v2.diff 与我自己 diff 两版的结果逐字相同：
  - 只改了文件头三处（第 2 版的说明；“登记内容的一部分”，第 117 通道在 N = 26000 那套；两次重算 24000 应相同）；
  - 加了两行守卫（第 29、30 行），放在 done 行检查之后、脚本哈希检查之前：有 'still running after' 行就退出，pgrep -f 'check_a25000_(chain[ABC]\.sh|[a-z0-9]+\.py)' 命中就退出；
  - 其余逐行不变。S1、S2 都落实了。
- 实例暂存：
  - upload_a25000/l03x_v2/check_a25000_l03x.sh：4,103 B，81640d0d5fdee047，修改时间 11:01:38，与容器相同；
  - 第 1 版 upload_a25000/l03x/check_a25000_l03x.sh 仍是 3,455 B、3ae09cb1c334462e、10:52:17，没动；
  - lm05b_agents/ 里还没有 check_a25000_l03x.sh，也没有任何 l03x 的输出。
- S3 的数，按安静 n 87 重算全部一致：
  - 安静中位 71,630.4；
  - 链：A+B n 11 −112（−0.16%，p 0.01），链 C 单独 n 11 −46（−0.065%，p 0.26），整个链时段 n 24 −65（−0.09%，p 0.04）；
  - 04:30 的窗口：+12、−54、−53，05:36:13 那条 +54。
  - 04:30 两个窗口的 p，我得 0.52、0.47，你写 0.53、0.48，是正态近似的细节差别；只作参考，不用改。

**pgrep -f 误拒的风险：可以接受。**
- pgrep 不会匹配它自己。
- l03x 自己和 nohup、setsid 的命令行只含 check_a25000_l03x.sh，不匹配这个式子。
- 终端里交互 bash 的命令行是 shell 本身，不是敲进去的那行。
- 结果分析和红队只用 contents API，不起进程。
- 误拒只会不启动，并印出原因，不会多跑。
- 两点提醒，可写进提醒第 4 步：
  - 不要从一条含这串字的 bash -c 里起它，也不要在有人用 less、tail、vim 开着某个 check_a25000_*.py 或链脚本时起它；
  - 它要是以“still running”拒绝，先用 pgrep -af 'check_a25000_' 看匹配到的是什么，再决定。
- 可选：式子里的 [a-z0-9]+ 匹配不到 check_a25000_ext_diag.py（名字带下划线）。每个检查脚本都在某条链的 bash 下跑，链脚本那一项会先命中，所以只有链被杀、ext_diag 留成孤儿进程时才会漏；要补就改成 [a-z0-9_]+。不改也行。
