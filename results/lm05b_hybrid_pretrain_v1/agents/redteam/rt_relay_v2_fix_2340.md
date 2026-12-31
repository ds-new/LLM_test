# 红队复核：接力 v2 修改版（针对 rt_relay_v2_2050.md 的修改；12-28 23:37 – 12-29 00:15，只读）

**结论：可以启动，但有一个前提：启动前在实例上做一条只读核对（N1，见第一节）。核对不通过，就先改 relay_lib.py 的 proc_age_s（2 行），改完再启动。**

- 上次的 I1、I2 和 M1–M9 都已落实，我逐条核过代码，并复跑了关键的模拟用例。
- 新引入的问题有 1 条重要：发信号前的"进程年龄"按 /proc/uptime 计算。如果实例上的 /proc/uptime 被虚拟化（LXCFS 那类做法会这样），算出的年龄全是负数，接力一个 SIGTERM 都不会发。我已在容器里复现。这样一来，磁盘闸门和 R9 配置监视器都会悄悄失效，比 20:47 版还差。
- 没有阻断项。

做法：
- 21 个交付文件与新的 SHA256SUMS（2ce10cce97212b07）逐个核对，全部一致；与你给的 10 个哈希也一致。eval_dedup_en.py 和 overlap_score4_1820.py 没变。
- 用我 20:52 留的快照（/tmp/rt_relay_v2/agents_snapshot_2052）对新版做 diff，只审改动部分和它们牵连的路径。
- 测试和模拟都在 /tmp/rt_relay_v2b/ 的副本上跑，nice 19，同时只跑一个。没碰实例，没用浏览器，被审文件没改。

## 一、发现

阻断 0 条，重要 1 条，次要 3 条。行号指新 SHA256SUMS 登记的版本。

### N1（重要）进程年龄的时钟基准：/proc/uptime 被虚拟化时，接力一个信号都不发

- **文件**：relay_lib.py:325-329（proc_age_s），:331-347（pick_and_signal 里的 `if age < min_age`，第 339 行），:350-361（cmd_stop_training）。
- **原理**：年龄 = /proc/uptime 的第一项 − /proc/PID/stat 的 starttime / CLK_TCK。
  - starttime 永远是相对宿主机开机计的。
  - 容器平台如果用 LXCFS 一类方式虚拟化 /proc/uptime，读到的是"容器开机至今"，比宿主机小得多。
- **后果**：
  - 所有 worker 的年龄都成了负数。
  - 磁盘闸门（`--min-age 60`）和"只发新 worker"（第 157 行）都不发。
  - R9 发现 bad 后"立刻发"（第 153 行，min_age 默认 0.0）也不发，因为负数 < 0。
  - 状态文件里照样写"SIGTERM to its lm05b.train workers"，实际没有任何进程收到信号。
- **实测**（/tmp/rt_relay_v2b/age/demo.py）：起一个命令行为 `python -u -m lm05b.train` 的替身 worker，等它活过 65 秒。
  - 把 /proc/uptime 伪造成 600 秒：算出年龄 −3765 秒，`"signalled": "none"`，替身没收到信号。
  - 用真实的 /proc/uptime：年龄 66 秒，信号发出，替身 exit 3。
- **为什么模拟测不出来**：这个容器里 /proc/uptime、CLOCK_BOOTTIME 和进程 starttime 三者一致（4184.71 / 4184.71 / 4184.68），所以 resignal_* 等用例都通过。实例上是否一致，我在容器里无法确认。
- **启动前在实例上的只读核对**（二选一，都不发任何信号）：
  - `python3 -c "import time; u=float(open('/proc/uptime').read().split()[0]); b=time.clock_gettime(time.CLOCK_BOOTTIME); print(u, b, abs(u-b))"`：最后一个数应小于 2。
  - `cd /root/autodl-tmp/lm05b_agents && python3 -c "import sys; sys.path.insert(0,'relay_v2'); import relay_lib as L; print([(p, round(L.proc_age_s(s))) for p,s,c in L.proc_table() if L.match_kind(c,'workers')])"`：应列出两个阶段 1 worker，年龄约等于它们 12-27 08:05 启动至今的秒数，例如 12-29 12:00 时约 187,000。
  - 不要用 `stop-training` 子命令来做这个核对：参数敲错就会给正在跑的阶段 1 发 SIGTERM。
- **建议的改法**（如果核对不通过，或者想一劳永逸）：
  - proc_age_s 里的 `up` 改用 `time.clock_gettime(time.CLOCK_BOOTTIME)`。它与 starttime 同一个基准，有 time namespace 时两者同样平移，LXCFS 也不改它。
  - 或者改成相对 /proc/self/stat 的 starttime 计算：`(自己的 starttime − worker 的 starttime) / CLK_TCK`。
  - 再加一个单元测试：伪造 /proc/uptime 之后，年龄仍然正确。
  - 改完只需复跑单元测试，以及模拟用例 resignal_retry、resignal_lost、stale_tmp、config_watch。

### 次要

| 编号 | 文件:行 | 情形 | 建议 |
|---|---|---|---|
| N2 | relay_after_stage1_v2.sh:342-344 | sel_wait 从原来的约 04:00 挪到了臂 A 之前：S1 打分要先等后台选择缓存建完。接力启动得太晚，或者选择缓存比预计慢（上限 SELECT_TIMEOUT 240 分钟）时，约 22:45 起两张卡空等 | 设计说明第十节写明：接力最晚在阶段 1 结束前约 1.5 小时启动（18:00 的期限已满足）；启动后第一次检查看 dedup_select.log 是否已出现 "selection (built)"。可选：把 S1 的打分挪到 A 跑完之后、A 打分之前，A 照样约 00:36 出降幅，选择缓存也就不在关键路径上了 |
| N3 | relay_lib.py:419-431（env-record） | 隐藏规则只认 KEY/TOKEN/HOST/URL 等名字。实例特有的标识（例如名字里带 UUID 或 AutoDL 的平台变量）的值会照记进 relay_status.json。这个文件如果随上传包进了公开的 GitHub，会带出实例标识 | 隐藏规则加上 `UUID\|AUTODL\|(^\|_)ID$`；或者上传前去掉状态文件里的 env 键 |
| N4 | relay_after_stage1_v2.sh:190 | 磁盘停下后统一写 "checkpoint saved"。但 worker 不满 60 秒、或在信号处理装好之前被杀、重试又耗尽时，其实没有存下新的检查点（续训会从上一个检查点或 S1 开始，这一点本身没问题） | 文案改成"已发 SIGTERM；有没有存盘看 runs.<名>.signals 和日志里的 exit status 3" |

## 二、按你点名的五点逐条核对

**1. I1、I2 是否堵住了上次写的情形**

- **I1**：已堵住。
  - 部署和部署后预检之后，用与各臂相同的 score()（第 208-221 行，单卡，同样的限时，带 --require-cache）给 step_00022889 打分。
  - 每臂一跑完就打分；A 打完立刻调 drop_check（第 392 行），把 clean32_drop_A 写进状态文件。低于线写 warnings.A_drop_below_1pct，缺分数写 A_drop_unavailable 并注明改走 CPU 手工核对。
  - ab_decide_v2 只在 descriptive 里记 S1 值、降幅和标记。我读了 _decide：规则没有任何地方读 desc。单元测试 test_s1_drop_is_descriptive_only 用五种 S1 输入验证决定不变。
  - 模拟 drop_below（复跑，PASS）：A 只降 0.58%，警告在 B 启动之前已经写入。
  - 模拟 normal（复跑，PASS）：打分顺序为 S1 → A → A 打分 → B……；降幅 1.50%，不写警告。
- **I2 (a) 残留的 .tmp**：已堵住。lib saving（:363-382）只在 .tmp 本身或其中文件 180 秒内被写过时才跳过。
  - 模拟 stale_tmp（PASS）：一个一小时前留下的 step_00022896.tmp 在场时，照常读数 8 次、跳过 0 次，闸门触发，状态 3，残留文件原样保留。
  - 模拟 save_dip（PASS）：存盘期间剩余掉到 1.72 GiB（阈值 2），跳过 10 次，从未触发；存完回到 2.3 GiB；平均用的正是登记的 4 个步数。"写检查点时跳过"这个分支第一次真正走到。
- **I2 (b) 信号落在装好信号处理之前**：已堵住，前提是 N1 不成立。
  - 闸门只给活满 60 秒的 worker 发信号。train.py 在第 193 行装信号处理，之前只有导入和 init_process_group，通常是几秒到二十几秒。
  - 万一某个 worker 超过 60 秒才装好、被默认动作杀掉，run_train.sh 会重试；重试的新 worker 满 60 秒后（--only-new）会再收到一次。不会出现没有闸门保护的长时间训练。
  - 模拟 resignal_retry：第一次跑时被我自己的替身进程干扰（见第四节），复跑 PASS。2 次尝试，4 个不同的 pid 都收到了信号，第二次尝试 exit status 3。
- **I2 (b) 信号落在两次尝试之间**：已堵住。当时没有 worker，`--quiet-if-none` 什么都不发、什么都不记；DISK_STOP 已经设上，所以下一次尝试的 worker 满 60 秒照发（第 157 行）。
- **I2 (b) 停前那次存盘失败**：已堵住。崩溃后重试，新 worker 满 60 秒收到 SIGTERM，跑完第一步就再次存盘停下。每次重试只花启动、编译加一步，次数受 MAX_RETRIES 限制。存盘留下的残留 .tmp 3 分钟后就不再挡住读数。
- **I2 (b) 信号丢失**：模拟 resignal_lost（PASS）：两次低读数之后重发，signals 里有 2 条记录。

**2. 新加的重发会不会误伤**

- **发给谁**：只发给命令行匹配 `python [-x] -m lm05b.train` 的进程。torchrun、run_train.sh、pytest、各个 check 脚本都不匹配。
  - 但这台机器上任何 `-m lm05b.train` 进程都会被波及，包括 CPU 冒烟测试。见第四节：我自己的替身进程就把一个模拟用例挡住了。所以接力运行期间实例上不能再起这类进程，这本来就是 R2 已登记的规则。
- **存盘时会不会打断**：不会。
  - 闸门那条路只在不处于存盘时才发（第 162 行之后的 else 分支）。
  - 即使信号恰好在存盘时到达，train.py 的处理函数也只是置一个标志。普通磁盘文件的 write 不会被信号打断（不是"慢"系统调用），Python 层面也会自动重试。
  - 重复的 SIGTERM 只会多打印一行。
  - 信号在一次常规存盘中途到达，会在下一步再存一次盘：多占 4.2 GiB，而且只是短暂的，保留规则随后就释放。
- **只发新 worker 的记录**按 (pid, 起始时间) 记，pid 被复用也不会搞错（有单元测试）。

**3. M3、M4、M7 停下时是否不删东西、只停下等人**

- 都是：这三条路径里没有任何 rm，只有 `fail`。
  - M3：臂记 config_stopped（第 381-382 行），退火见第 434 行；重启时，配置检查为 bad 的臂和退火都拒绝续训（第 361-363、418-420 行）。
  - M4：沿用决定时，第 396 行的 rm 和重新打分都不执行（整段在 KEEP_DECISION=0 分支里）。
  - M7：缺检查点就停下，写明缺哪个（第 444-447 行）；模拟 avg_missing（PASS）没有生成 avg_last4。
- 整个接力里剩下的删除只有：
  - 登记过的各臂 optim.pt；
  - 接力自己的输出文件（去副本 JSON、决定、gate JSON、$TMPDIR 里的信号记录）；
  - 预检用的临时副本。
- 另外要说明：train.py 自己的保留规则是配置里登记好的，不归接力管。按 M7 的写法，如果退火最后约 1,100 步里因磁盘停过一次，保留规则会删掉 27500。这时接力停在平均之前等人，是符合 21:35 决定的结果。

**4. 新用例是否真的走到了被测分支**

- 都走到了：
  - save_dip：跳过 10 次，存盘期间剩余确实低于阈值；
  - stale_tmp：有残留文件，读数 8 次，触发；
  - resignal_retry：第 0 次尝试没有信号处理被杀，第 1 次尝试 4 个 pid；
  - resignal_lost：2 次信号；
  - drop_below：警告写在 B 之前；
  - selection_fails：4 次打分都是 rc 3，并有 unavailable 警告；
  - avg_missing：在平均前停下；
  - lock_after_kill：选择任务还活着，但没有进程持锁，第二个接力拿到了锁。
- 每个用例的判定都检查了"分支确实发生过"，不只是看最后的结局。
- 唯一测不到的是 N1：这个容器的时钟基准是一致的。

**5. 新引入的问题**：N1（重要）和 N2–N4（次要），见上文。另外核对过、没有问题的：
- unset 之后 run_train.sh 用回与阶段 1 相同的默认值（OMP 8，默认 PYTORCH_CUDA_ALLOC_CONF 和 LOG_DIR）；
- 预检和演练加了 `CUDA_VISIBLE_DEVICES=` 后，并不比原来已经在做的无 GPU CPU 测试多出新的导入风险；
- `9>&- 8>&-` 去掉了后台任务持锁的问题。接力被杀后，孤立运行的臂由 GPU 闸门（部署、每臂之前等待 30 分钟）挡住，重启的接力不会与它同时跑；
- KEEP_DECISION 的三个条件都满足才沿用原决定；
- avg-ckpts 启动时核对网格：22889 + 5,723 = 28612，最后 4 个是 27500/28000/28500/28612；
- 磁盘写满时 stop-training 仍会先发出信号，再去写记录（写失败只丢记录）。

## 三、启动前清单的增补（在 rt_relay_v2_2050.md 第五节的基础上）

1. N1 的核对，任选第一节里的一条命令。不通过就不启动。
2. 接力运行期间，实例上不要起任何命令行带 `-m lm05b.train` 的进程，包括 CPU 冒烟测试。它们会挡住 GPU 闸门，闸门触发后也会被 SIGTERM 波及。
3. 启动后第一次检查（约启动后 1 小时内）看 dedup_select.log 是否已出现 "selection (built)"（N2）。
4. 约 00:40 看 relay_status.json 的 clean32_drop_A 和 warnings。有 A_drop_below_1pct 就立刻告诉用户；有 A_drop_unavailable 就按改法 (b) 用 CPU fp32 手工补做。

## 四、我复跑的测试和用例（/tmp/rt_relay_v2b/）

1. 接力单元测试（副本；LM05B_CODE 指向阶段 1 正在跑的代码 lm05b_acap，LM05B_V31_TREE 指向 lm05b_v31）：39 passed，实例才有的那个用例也跑了。
2. 模拟（复制了交付方的 sim2 并改了它自己的路径；用例里的交付文件逐字节相同）：
   - 第一批：stale_tmp、resignal_retry、resignal_lost、drop_below、avg_missing、lock_after_kill、selection_fails、save_dip、normal（含重跑），10 项检查中 9 项通过。
   - 没通过的是 resignal_retry，原因是我的失误：它运行期间我在旁边跑 N1 的演示，起了一个命令行为 `python -u -m lm05b.train` 的替身进程。接力的忙闲检查因此判为"有训练进程"，等满 1 分钟后停在退火之前。这反过来证明 R2 的锚定检测在起作用。
   - 单独复跑 resignal_retry：PASS（237 秒）。
   - 合计 10 个用例 11 项检查全部通过。
3. N1 演示（/tmp/rt_relay_v2b/age/demo.py）：伪造的 /proc/uptime 下不发信号，真实的下发信号、替身 exit 3。
4. 容器里的时钟比对：/proc/uptime、CLOCK_BOOTTIME 和刚起的进程的 starttime 三者一致。

没做：
- 全部 34 个模拟用例（交付方已跑过，我挑了这次新增的和受改动牵连的）；
- P5 和部署测试（这两部分代码没改，SHA256SUMS 里的哈希与上次相同）。
