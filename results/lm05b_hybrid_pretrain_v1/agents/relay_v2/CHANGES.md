# 接力 v2：逐条对应红队条目与决定

依据：redteam/rt_deliv_1415.md 的各条目、12-28 16:00 决定、redteam/rt_check_1820.md 第 3、12 条（主智能体 19:xx 补充），以及红队复审 redteam/rt_relay_v2_2050.md（sha256 前 16 位 5d38bae205c9311a）和 decisions.md 12-28 21:35 条目。

本文用的简称：
- "接力"：relay_v2/relay_after_stage1_v2.sh
- "lib"：relay_v2/relay_lib.py
- "决定脚本"：relay_v2/ab_decide_v2.py
- "部署脚本"：relay_v2/deploy_v31_gated.py

行号对应 SHA256SUMS 里登记的版本（21:35 修改后的版本；下面 20:47 各节的行号已逐条改到这一版）。

测试编号：
- 模拟/xxx：/tmp/relay_v2_tests/sim2/cases.py 的用例。原样运行交付的接力，只缩短 relay.env 里的等待时间。
- 单元/xxx：relay_v2/tests/test_relay_v2.py。
- P5/xxx：relay_v2/code_tests/test_v31_p5.py。
- 部署/xxx：/tmp/relay_v2_tests/deploy/test_deploy_gated.py。

结果见 TESTS.md。v1 的文件（relay/ 下）和 /home/claude/lm05b_v31 都没改，已逐字节核对。

# 21:35 修改：红队复审 rt_relay_v2_2050.md 的 I1、I2、M1–M9

改动的交付文件：接力、lib、决定脚本、relay.env、tests/test_relay_v2.py、r12/README.md 和 r12/README.md.diff，以及设计说明 anneal_ab_design_1820.md（第四、八、十节同步）。
- agents/eval_dedup_en.py 和 agents/overlap_score4_1820.py 一个字节都没改（仍为 0b0997c0cbaf23e0、6e8c5297c13cabc1），22:30 检查同步到实例的版本可以照用。
- 部署脚本、r12/apply_r12.py、code_tests/、configs/ 没改。
- 改完重跑的测试见 TESTS.md 开头的"21:35 修改后的复核"。

## I1（重要）A 臂降幅低于 1.0% 要立刻告诉用户 —— 按改法 (a)

**改法**：
- 给 step_00022889 打分：
  - 部署和部署后预检之后、臂 A 之前，先等后台选择缓存建完（sel_wait，第 198-206 行）。
  - 再用与各臂相同的 score()（第 208-221 行）给它打分，输出 relay_v2/s1_22889_dedup.json（第 31、342-344 行）。
  - 命令完全相同：一张卡、同样的限时、同一个 --cache，都带 --require-cache。
- 打分挪进臂循环：
  - 每臂一跑完就打分，复用的已完成臂也重新打分（第 390-391 行）。
  - 每臂开头先删掉它的旧结果（第 348 行）。
- 臂 A 打完分立刻调用 drop_check（第 223-226、392 行），也就是 lib clean32-drop（lib 第 431-484 行）：
  - 算 clean32_drop_rel_A = 1 − bpb(A)/bpb(S1)，与 1.0% 比较，结果写进 relay_status.json 的 clean32_drop_A。
  - 低于 1.0% 时写 warnings.A_drop_below_1pct，内容有两边数值、降幅和"立刻告诉用户"；relay.log 里打一行 BELOW。
  - 任一边没有分数时写 warnings.A_drop_unavailable，并注明要按红队改法 (b) 手工补做。没有分数的情形：S1 或 A 的打分失败、A 没跑完（第 386 行）。
  - 每次重算前先清掉这两个键的旧值。
- 决定脚本在 descriptive 里加 clean32_bpb_S1、clean32_drop_rel_A、A_drop_below_1pct 和 drop_note（第 42、134-142、156-166 行），并在 inputs 里记 s1_22889_dedup.json 的哈希。
  - S1 文件只认 step 为 22889 的，臂的文件只认终点步。
  - 规则不读 descriptive。

**测试**：
- 单元/test_s1_drop_is_descriptive_only（第 223 行）：
  - 五种 S1 文件：降幅 1.51%、降幅 0.94%、缺失、坏 JSON、步数不对；
  - 决定完全相同；
  - 两个有效情形的降幅与 lib 的读数一致到 1e-12。
- 单元/test_clean32_drop_records_the_warning（第 257 行）：
  - 低于线时写警告，回到线上警告消失；
  - 缺 S1 时写 unavailable，--why 给的原因照写；
  - 别的警告不受影响。
- 模拟/normal：
  - 打分顺序为 S1 → A 跑 → A 打分 → B 跑 → B 打分 → A_rep 跑 → A_rep 打分；
  - 降幅 1.50%，不低于 1%，没有警告；
  - ab_decision.json 的 descriptive 与状态文件一致。
- 模拟/drop_below：A 的 32 篇只降 0.58%，B 启动之前警告已经写入；决定与 normal 相同。
- 模拟/selection_fails：所有分数都失败，警告为 unavailable。

## I2（重要）运行期磁盘闸门的两处盲区 —— (a)(b)(c) 都做

**(a) 只在存盘正在进行时跳过**：
- 接力第 162-163 行改用 lib saving（lib 第 363-382 行）。
- 只有 ckpt/ 下有 step_*.tmp、且它本身或其中的文件在 SAVE_FRESH_S=180 秒内被写过（第 37 行），才算正在存盘。
- 存盘中途死掉留下的旧 .tmp 不再让闸门失效。
- 每次运行记下读数次数和因存盘跳过的次数，写在 runs.<名>.disk_readings（第 183 行）。

**(b) 闸门触发后保持有效**（第 156-157、168-174 行）：
- 第一次连续两次低于阈值：记下 DISK_STOP，给活满 60 秒（SIG_MIN_AGE_S，第 38 行）的 lm05b.train worker 发 SIGTERM。
- 之后每再有连续两次低读数、而且还有 worker，就再给全部活满 60 秒的 worker 发一次。train.py 收到 SIGTERM 只置一个标志，重复发没有副作用。
- 每轮循环都看有没有新出现的 worker（run_train.sh 的重试）。新 worker 活满 60 秒就发一次（--only-new；已发过的按 pid 加起始时间记在 $TMPDIR/relay_v2_signalled_<名>.json）。
- 不满 60 秒的不发：这时 train.py 可能还没装好信号处理（train.py:193 之前），SIGTERM 的默认动作会直接杀掉它。红队复现的正是这种情形。
- 配置监视器（R9）同样保持有效：
  - 发现 bad 后立刻发一次，因为配置检查那一行打印在信号处理装好之后；
  - 之后的新 worker 活满 60 秒也发。
- 每次发信号时 lib stop-training 的输出追加到 runs.<名>.signals，最多留 100 条（signal_workers，第 129-134 行；lib 第 325-361、385-396 行）。输出含时间、各 worker 的年龄、发给了谁。
- 只给 lm05b.train worker 发，不碰 torchrun 和 run_train.sh。

**(c) 模拟器补"运行中途按间隔存盘"**：
- sim2/fake_train.py 新增 live 模式：
  - 按 train.py 的网格边训练边存盘，过程是 step_N.tmp → 改名 → DONE，再执行与 train_utils 相同的保留规则；
  - 存盘可以放慢；
  - 收到 SIGTERM 后在这一步存盘并停下。
- 新用例：
  - 模拟/save_dip：退火期间的存盘让剩余跌破阈值（约 1.7 GiB，阈值 2），存完回到约 2.3 GiB。闸门在存盘期间不读数，从未触发，照常完成。"写检查点时跳过"这个分支第一次真正走到。
  - 模拟/stale_tmp：有一个 1 小时前留下的 step_00022896.tmp，剩余也低于阈值。闸门照常读数、触发并停下；那个残留文件原样保留。
  - 模拟/resignal_retry：第 0 次尝试的 worker 没装信号处理，被 SIGTERM 杀掉（exit 1），run_train.sh 重试。重试的两个 worker 活满 60 秒后也收到 SIGTERM，存盘停下（状态 3）。状态文件里记了 4 个不同的 pid。
  - 模拟/resignal_lost：worker 丢掉了第一个 SIGTERM。闸门再过两次低读数后重发，第一次尝试就停下。
- 单元测试只测纯函数，不真发信号，因为实例上的预检会在阶段 1 训练期间跑这些测试：
  - 单元/test_saving_only_while_a_tmp_is_fresh（第 279 行）；
  - 单元/test_signals_respect_age_and_record（第 300 行）。

**阈值保持 6 GiB，不提到 8**（21:35 决定）：
- 磁盘账里退火存盘瞬间的最低点约 7.9 GiB，而账里还没算导出、lm-eval 缓存和 inductor 缓存，阈值 8 可能把健康的退火停下。
- 阈值 6 时，触发后那次约 4.2 GiB 的存盘仍放得下：停后约剩 1.8 GiB，保留规则随后还会再腾出约 4.2 GiB。
- 现在存盘期间不读数，所以阈值只在两次存盘之间起作用，账上这段时间约剩 12.1 GiB。
- relay.env 第 10-13 行写了这个理由。

## M1 继承启动 shell 的环境

**改法**：
- 第 27 行 `unset CUDA_VISIBLE_DEVICES MAX_RETRIES LOG_DIR OMP_NUM_THREADS PYTORCH_CUDA_ALLOC_CONF`。
- source lm05b_env.sh、设好 TMPDIR 之后，把环境记一次进状态文件的 env 键（第 244 行；lib env-record 第 419-429 行）。
  - 变量名全记。
  - 名字里有 KEY、TOKEN、SECRET、PASS、SSH、HOST、ADDR、URL、PORT 等、可能带密钥或机器地址的，不记值。

**测试**：
- 模拟/normal：从带 CUDA_VISIBLE_DEVICES=1、MAX_RETRIES=5、OMP_NUM_THREADS=7、LOG_DIR、PYTORCH_CUDA_ALLOC_CONF 的 shell 启动。
  - 每次训练启动看到的都是：CUDA_VISIBLE_DEVICES 未设，OMP 为 8（run_train.sh 的默认），臂重试 1 次，退火用默认重试；
  - 状态文件的 env 里没有这些变量；
  - 继承来的 LOG_DIR 没有被创建。
- 单元/test_state_helpers_env_lock_append：密钥和地址类变量不记值。

## M2 后台子进程继承锁

**改法**：
- 以下子进程都加 `9>&- 8>&-`，接力被杀之后没有子进程还拿着 relay.lock：
  - 选择缓存任务（第 275 行）；
  - 训练（第 145 行）；
  - 打分（第 213 行）；
  - 等待时的 sleep（第 59、296 行）。
- 拿锁失败时列出持锁的进程（第 230-236 行；lib lock-holders 第 398-416 行，排除自己和接力本身）。

**测试**：
- 模拟/double_start：第二个启动打印出第一个接力的 pid 和命令行。
- 模拟/lock_after_kill：选择任务还在跑时杀掉接力。之后没有进程持锁，新的接力拿到锁并开始运行。
- 单元/test_state_helpers_env_lock_append。

## M3 配置检查为 bad

**改法**：
- run_stage 跑完后，配置检查为 bad 就返回 3（第 184-187 行），优先于"因磁盘停下"。
- 臂（第 381-382 行，记为 config_stopped）和退火（第 434 行）遇到 3 都直接停下等人。不再当作"臂失败"、由规则 0 用 A 起退火。
- 重启时，配置检查为 bad 的臂（第 361-363 行）和退火（第 418-420 行）都不续训。

**测试**：模拟/config_watch。
- B 被停下后，接力也停下，A_rep 和退火都没有启动。
- 什么都不改直接重启，也不会续训 B。

## M4 重启时重新打分可能翻转决定

**改法**：
- 同时满足以下三条时沿用原决定，不打分，也不重跑决定脚本（第 334-340、404-407 行）：
  - 状态文件里已有 decision.action=anneal；
  - decision.choice 与 anneal.choice 相同；
  - runs/a800x2_anneal 已存在。
- 退火还没开始时，照旧重新打分、重新决定。

**测试**：
- 模拟/disk_anneal 第二步：重启后续训退火，历史里有 "kept"，没有新的打分调用，决定逐字节不变。
- 模拟/disk_before_avg 第二步。

## M5 REP_TARGET_PASSES 在启动时冻结

**改法**：
- relay.env 第 22-23 行注明。
- 代码也冻结：等待结束后重读时若它变了，记 warnings.rep_target_passes 并沿用启动时的值（第 239、302-306 行），部署后的子集核对就不会因此停下。

**测试**：模拟/env_changed。等待中把它从 1.6 改成 1.5：有警告，部署后的子集核对为 unchanged，照常完成。

## M6 线程数和 GPU

**改法**：
- 预检的 CPU 测试用 OMP_NUM_THREADS=3（第 90 行），与 11:15 第 6 条一致。
- 配置演练、配置比对、数据闸门都加 `CUDA_VISIBLE_DEVICES=`（第 104、108、116、121 行）。

**测试**：模拟/normal。python 桩会记下环境：
- 两次预检的 pytest 都是 CUDA_VISIBLE_DEVICES 为空、OMP=3；
- 4 次演练和 2 次比对都是 CUDA_VISIBLE_DEVICES 为空。

## M7 平均登记的步数

**改法**：
- 第 36 行登记 AVG_STEPS="27500 28000 28500 28612"。
- 启动时核对它正是退火配置存盘网格的最后 4 个（第 257-258 行；lib save_grid、avg_ckpts，第 487-518 行）。网格是 ckpt_interval 的倍数加终点。不符就不启动。
- 平均前逐个核对这 4 个检查点是否完整：DONE、model.pt，以及 meta.json 里的步数。然后用 `avg_ckpt --ckpts` 平均它们（第 444-447 行）。
- 缺任何一个就停下等人，写明缺哪个，不拿别的检查点顶替。
- 这种情况在实际中会出现：最后约 1,100 步里只要有一次因磁盘停下，那个不在网格上的检查点就会让保留规则删掉 27500。这时接力停在平均之前，退火本身已经完成。

**测试**：
- 单元/test_avg_ckpts_uses_the_registered_steps（第 317 行）：网格、缺 27500、错误的步数列表、命令行退出码。
- 模拟/avg_missing。
- 模拟/normal 和模拟/save_dip：averaged_from 正是这 4 个。

## M8 README 第 28 行（只改文档）

见下文 R12。单元/test_r12_files_* 新增一条检查：任何一行 run_train.sh 命令都不能带 AUTO_SHUTDOWN=1。

## M9 选择缓存失败被悄悄吞掉

**改法**：
- 原来第 301 行的等待挪进 sel_wait（第 198-206 行）。返回码非 0 时记 warnings.dedup_selection，并在日志里写一行。
- 所有打分都带 --require-cache（第 213 行）。
- 没有缓存时 eval_dedup_en.py 以 3 退出，记为 "no valid selection cache"，决定按登记的办法退回 val/en_web/bpb。

**测试**：
- 模拟/selection_fails。
- 模拟/normal：4 次打分都带 --require-cache。

## 其他

- anneal_ab_Arep.yaml 的"第 11 行"改正为第 12 行。
- 下文 20:47 各节的行号全部改到当前版本。内容有变化的几处注明了 21:35 的改动：R6 打分、R9 监视器、R10、R12、磁盘闸门、32 篇。
- 清掉了 relay_v2/ 下 20:47 那次测试运行留下的 __pycache__ 和 .pytest_cache。它们不是交付文件。
- 设计说明同步：
  - 第四节加了 I1 的降幅读数；
  - 第八节的表补了 I2、M3、M4、M7、M9 的处理；
  - 第十节的步骤和时间改成先给 step_00022889 打分、每臂跑完就打分、平均登记的 4 个步数，并写明阈值不提到 8 的理由。

# 20:47 版本的各条（行号已改到当前版本）

## R1 接力没有清掉 AUTO_SHUTDOWN —— 采纳

**改法**，三层保险：
- 第 26 行 `export AUTO_SHUTDOWN=0`。
- 每次读入 relay.env（第 68 行）和 lm05b_env.sh（第 241 行）之后再设一次。
- 每次启动 run_train.sh 都显式传 `env ... AUTO_SHUTDOWN=0`（第 144 行）。
- 状态文件 relay.AUTO_SHUTDOWN 记下实际值。

**同类风险，一并处理**：watchdog 在 agents/ARM_IDLE_SHUTDOWN 存在、且 30 分钟没有 lm05b 任务时会关机（watchdog.py:199-204）。若这个文件存在，接力结束或停下 30 分钟后机器照样会关。
- 接力启动时发现该文件就拒绝启动（第 245-246 行）。这时阶段 1 仍在运行，不会触发空闲关机；是否保留由人决定，接力不删这个文件。
- 等待结束后才出现的，只记警告并继续（第 308 行），因为此时停下反而会触发关机。
- 结束时的 done 信息里也会提示（第 449 行）。

**测试**：
- 模拟/normal：从带 AUTO_SHUTDOWN=1 的环境启动，每次启动收到的都是 AUTO_SHUTDOWN=0，shutdown 桩一次也没被调用。
- 模拟/idle_marker。

## R2 pgrep 子串匹配 —— 采纳

**改法**：
- 进程识别全部改成从行首锚定的模式（lib 第 72-79 行），扫描 /proc/*/cmdline（lib 第 244 行起），不用 pgrep -f。
- 等待：启动时只找一次 stage-1 launcher（第 280 行），记下 PID 和进程起始时间，之后只用 /proc/PID/stat 判断它是否还活着（第 48-52、288-297 行）。PID 被复用时起始时间不同，算作已退出。
- 启动时 launcher 已不在，就直接做结束判断（第 281-284 行）。
- 部署闸门：部署脚本第 54-58 行调用 lib.busy_state（lib 第 279、306 行起）。三条都满足才算空闲：
  - nvidia-smi 计算进程表为空；
  - 每张卡显存占用不超过 2048 MiB（容器里进程表可能看不到别的命名空间的进程）；
  - 没有锚定模式匹配到的训练或启动进程。
- 同一闸门也用在每臂、打分和退火之前（gpu_free_wait，第 53-61 行）。

**登记要求**：接力自己的命令行都不含 lm05b.train、run_train.sh、launch_stage1_v3.sh。只在它真正启动训练时才有 run_train.sh 进程。

**模拟中发现并修正的问题**：
- 已退出、但没被回收的 launcher 是僵尸进程，/proc/PID/stat 还在、起始时间不变，旧写法会让接力一直等下去。实例上 PID 1 若不回收孤儿进程，就会出现这种情况。
- 现在僵尸（状态 Z/X）算作已退出（第 50 行；lib 第 258 行）。

**测试**：
- 单元/test_anchored_patterns：红队 pgrep_demo2 的等待循环、tail -f、watch、vim、check_data、pytest 都不匹配；launcher、torchrun、worker、run_train.sh 都匹配。
- 单元/test_procs_finds_a_live_launcher...、单元/test_procs_skips_a_zombie_launcher（同时测 bash 的 proc_start）、单元/test_gpu_state_reads_a_stub_nvidia_smi。
- 模拟/normal：两个带这些字样的常驻等待命令始终在跑，接力照常等待和部署；等待期间接力自己会话里没有一个进程的命令行带这些字样。
- 模拟/gpu_busy。
- 部署/test_gate_*。

## R3 一臂失败就全停 —— 采纳

**改法**：
- 臂失败就记为 failed 并继续（第 383-387 行）。
- A 失败：剩下的臂记为 skipped，不再启动（第 350-352、386 行），因为它们对决定没有作用，省约 3.5 小时。
- 决定脚本规则 0 选 A（第 176-186 行）；完整退火也失败才停（第 430-436 行）。
- 检查时间：设计说明第十节给出约 22:50、00:35、04:30。由主智能体排程，接力不排程。

**测试**：模拟/b_fails、模拟/arep_fails、模拟/a_fails、模拟/a_anneal_fail，以及单元测试中对应的用例。

## R4 闸门都在阶段 1 结束后才跑 —— 采纳

**改法**：preflight()（第 77-127 行）在 $TMPDIR 下复制一份代码（lib copy-code，第 900 行起，只复制 lm05b/ tests/ configs/ scripts/ 和顶层小文件），在副本上依次做：
1. 叠上 patch v3.1：部署脚本加 --no-gate，备份写在临时目录，不碰 patch_v31/orig。
2. 安装 A/B 配置。
3. 以 nice 19、超时 30 分钟跑 CPU 测试（第 90-92 行）：test_train_e2e、test_v31，加上 P5 的 test_v31_p5。
4. 接力单元测试（第 93-95 行）。
5. 写出或核对 A_rep 子集 meta（第 97-99 行）。
6. 三臂数据闸门（第 100-114 行）。
7. 配置演练（第 115-120 行）。
8. 配置比对（第 121-125 行）。

调用时机：
- 启动时调用一次（第 270 行），配置演练用当时最新的阶段 1 检查点。
- 部署后在部署好的代码的新副本上再做一遍（第 330 行），配置演练用真的 step_00022889。

另外：
- 启动时检查要安装的配置文件与代码里已有的同名文件是否冲突（第 265-267 行）。
- 必需文件必须存在。

**测试**：模拟/preflight_fails、模拟/real_pytest（两次预检都跑真实测试）、模拟/normal（两轮记录齐全）。

## R5 不能重跑 —— 采纳

**改法**：
- 臂目录已存在（第 354-367 行），由 lib run-state（第 852 行起）判断：
  - 同时满足以下条件才复用：config.json 的数据源（名字、路径、权重）、init_from、z_loss、qk_gain_wd 都与本次相同，且有终点检查点、终点评测、日志里的 exit status 0；
  - 本接力因磁盘不足安全停下的臂可以续训（见文末第二项）；
  - 其他情况停下，并说明原因。
- 退火目录已存在（第 411-424 行）：
  - 本接力、本配比、本设置下已完成的，直接去做平均；
  - 本接力用同一配比开始、但没跑完的，由 run_train.sh 从最新检查点续训；
  - 其他情况停下。
- 打分前先删旧的 ab_X_dedup.json（第 348 行）；决定前先删旧的决定文件（第 396 行）。
- 状态为 done 时再启动，直接退出（第 237 行）。
- flock 防止双开（第 230-232 行）。v1 的锁文件存在就去拿它的锁：v1 在跑时拒绝启动，v2 运行期间 v1 也起不来（第 233-236 行）。

**测试**：
- 模拟/foreign_arm：外来目录导致停下；挪走后重启，A 被复用。
- 模拟/foreign_anneal。
- 模拟/normal 的第二次运行：直接退出。
- 模拟/double_start、模拟/v1_running、单元/test_run_state。

## R6 去副本分数的接口 —— 采纳

**改法**：
- agents/eval_dedup_en.py 把 JSON 原子地写到 --out（第 494 行起），stdout 只是日志。
- 脚本自己把 --code 放在 sys.path 最前面（第 303 行）。
- 有 GPU 就用 GPU、bf16 autocast，否则用 CPU（第 315 行）。
- 打分（score()，第 208-221 行；21:35 起每臂一跑完就打，并先给 step_00022889 打分，见 I1）：先删旧文件，用一张卡，`timeout -k 60` 限时 45 分钟，带 --require-cache（M9），失败就删掉不完整的输出并记录。
- 决定脚本 read_dedup（第 79 行起）把以下文件当作缺失：读不出、不是对象、值不是有限正数、没有文档集合哈希、打分步数不对。A 或 A_rep 缺失时，E 对所有臂退回 val/en_web/bpb，并标记。

**测试**：模拟/dedup_timeout、模拟/dedup_garbage、单元/test_unreadable_dedup_files_count_as_missing，以及 TESTS.md 第三节（stdout 里只有 "[model]" 那一行）。

## R7 非有限值 —— 采纳

**改法**：
- final_eval（决定脚本第 57 行起）只认 --final-step 那一步的评测，要求五个域都是有限正数。
- A 跑完却不合法时 action=stop_for_human，接力停下（第 402 行），不跑退火。
- B 或 A_rep 不合法就按无结果跳过。

**测试**：单元/test_A_finished_with_non_finite_eval_*（NaN、inf、负值）、单元/test_A_finished_without_final_eval_*、单元/test_nan_in_B_or_A_rep_*、单元/test_stale_records_*、模拟/a_nan、模拟/b_nan。

## R8 运行环境 —— 采纳

**改法**：
- source relay.env 里的 ENV_SH（第 240 行）。
- 核对 python 就是 $VENV/bin/python（第 242 行）。
- export TMPDIR=/root/autodl-tmp/tmp（第 243 行）。预检的临时副本也在数据盘上。

**测试**：模拟各用例状态文件里的 relay.python 和 relay.TMPDIR。

## R9 字符串比较 —— 采纳

**改法**：
- ZLOSS 按数值比较（lib check_settings 第 191 行起，第 216 行）。1e-4、0.0001、1.0e-4、1E-4 都等于默认值，不加 allow_config_change。
- 配置演练（lib 第 651 行起）用部署后代码的 train.config_changes：
  - z_loss 是默认值时，不允许有任何变化；
  - 否则只允许来源已知的 train.z_loss 一项。
- 启动后监视日志（第 149-155 行，lib log_verdict 第 743 行起）：列出其他变化时，向 lm05b.train 进程发 SIGTERM（lib 第 331-361 行；21:35 起此后新出现的 worker 满 60 秒也发，见 I2）。它们存盘后停下，run_train.sh 得到状态 3，不再重试。21:35 起（M3）这种变化算系统性问题，接力随即停下等人，不再按"臂失败"处理。
- 运行结束后再对全部尝试判定一次（第 179-196 行）。

**测试**：单元/test_settings_compare_numbers_as_numbers、单元/test_log_verdict、模拟/env_changed（1e-5 的路径）、模拟/config_watch。

## R10 设置冻结时点 —— 采纳

**改法**：
- 等待结束后重读 relay.env（第 300-307 行；REP_TARGET_PASSES 例外，启动时冻结，见 M5），此时的值用于所有臂和退火。
- 两次读数和改动的项记在 settings.start、settings.after_wait、settings.changed_after_wait、settings_in_force。

**测试**：模拟/env_changed。

## R11 臂的间隔 —— 采纳

**改法**：
- relay_v2/configs/train/a800x2_anneal_ab_v2.yaml：eval_interval 100000（第 28 行）、diag_interval 23289（第 30 行）、ckpt_interval 100000（第 31 行）。
- 文件名带 _v2，所以不会与 v1 的 a800x2_anneal_ab.yaml 冲突。
- 配置比对（lib 第 691 行起）检查这几个值；也检查臂与完整退火只在 run_name、max_steps、train_tokens、三个间隔和 keep_last_ckpts 上不同。

**测试**：P5/test_arm_intervals_give_one_eval_diag_ckpt_at_the_end（真实训练循环）、模拟/normal（每臂只有 step_00023289）。

## R12 文档残留 —— 采纳（新文件和补丁，不改 lm05b_v31 原文件）

**改法**：
- relay_v2/r12/ 下有 README.md、a800x2_anneal.yaml 和对应的 .diff。只改命令那一行：AUTO_SHUTDOWN=0，README 补上 main_hybrid_acap.yaml 和 --set z_loss=1e-4。YAML 解析结果与原文件相同。
- r12/apply_r12.py：只从已知原版本替换（591c7f05193a842b、a015bed597403ac2）；替换前核对 YAML 解析结果相同。
- 接力在部署后执行它（第 322-324 行），失败不影响接力。

**21:35 补改（M8，只改文档）**：README 第 28 行（8 卡通用快速上手）改成 AUTO_SHUTDOWN=0，并在它前面加两行说明：它是原计划的 8 卡做法，接着训 2×A800 这个模型要用 main_hybrid_acap.yaml 和 --set z_loss=1e-4（r12/README.md 第 28-30 行，README.md.diff 已重新生成）。**仍未改的**：两处删 step_00022000 的注释，以及第 47 行手动平均的 `--last 4`（接力自己按登记的步数平均，见 M7）。

**测试**：单元/test_r12_files_*、模拟/normal（两处都已替换）。

## P1、P2、P3、P6 —— 按 16:00 登记，代码不改

- P1、P2：l0gate/* 只看趋势。设计说明第四节写明；臂只在 23289 记一次。
- P3：train_src 不与同一步的 train/loss 对账。
- P6：QK 衰减作用于全部 6 个注意力层，wd 0.1 时累计因子约 0.47。设计说明第九节写明；QK_GAIN_WD > 0 才传 optim.qk_gain_wd。

## P4 部署部分失败 —— 采纳（新脚本，deploy_v31.sh 不动）

**改法**：部署脚本与 deploy_v31.sh 用同一张哈希表（单元测试核对），同样在 orig/ 下备份。
- 第一阶段（第 68-90 行）：把所有要换的文件写成 .new 并核对哈希。失败就删掉已写的 .new，报告"nothing changed"，退出码 1。
- 第二阶段（第 91-108 行）：逐个替换。失败就报告 "PARTIALLY DEPLOYED"，列出已换和未换的文件，说明重跑本脚本（或 deploy_v31.sh）会补齐，退出码 3。
- 接力对退出码 3 给出专门的停止信息（第 317-321 行）。

**测试**：部署/test_failure_while_writing_changes_nothing、部署/test_failure_while_moving_is_reported_partial_and_a_rerun_completes，以及红队 dsim 的各情形。

## P5 测试覆盖 —— 采纳

**改法**：relay_v2/code_tests/test_v31_p5.py 有三个用例：
- lr_mult_scalar=0.5 的 QK 衰减（第 27 行）；
- 2 rank gloo 加注入异常（第 81 行）；
- R11 的间隔（第 109 行）。

接力两次预检都跑它们。

**测试**：
- 3 passed。
- 变异测试：去掉 lr_mult_scalar 的乘法后，新用例失败，原有用例照样通过。

## D1 C 可被选中 —— 采纳（C 不再跑）

**改法**：
- ARMS 只允许 A、B、A_rep，且必须含 A。
- min(M5) 只在 A、B 之间取（决定脚本第 225 行）。
- 选择只能是 A 或 B，三处把关：决定脚本第 126-131 行的断言、lib data_of 第 522-533 行、接力第 405-406 行。

**测试**：单元/test_A_rep_best_everywhere_*、单元/test_fuzz_choice_is_never_A_rep（300 组）、单元/test_data_of_*、模拟/arep_wins。

## D2 测不到重复 —— 采纳（A_rep 探针）

**改法**：
- 数据配置 relay_v2/configs/data/anneal_ab_Arep.yaml（第 12 行指向 meta_rep_sub.json；20:47 版本误写成第 11 行）。
- lib rep_subset（第 543 行起）：
  - 每个分片取前缀，按比例分配；
  - 目标 1.6 遍，界限 1.3–2.0；
  - train_tokens 写对；
  - 内容确定，不覆盖内容不同的已有文件。
- 子集大小由配置推出（第 253-255 行）。选中的分片和遍数记在 rep_subset.start / post。
- 数据闸门按臂预算 4.194e8：最多 2.0 遍，子集至少 1.3 遍（第 103-106 行；lib 第 629 行起）。
- A 与 A_rep 用同一个去副本缓存；决定脚本核对文档集合哈希（第 201 行）。

**测试**：单元/test_rep_subset_*（含真实 TokenSource 和 check_data）、单元/test_gate_json、单元/test_dedup_document_sets_must_match、模拟/arep_worse_b。

## D3 阈值没有噪声估计 —— 采纳

**改法**：
- 报告所有相对 A 的差值（决定脚本第 215-217 行）。
- 每个检验写出 value、threshold、margin、pass、decisive；离阈值 0.001 以内标 near_line（决定脚本第 252-254 行）。
- 另报"评测抽样"的配对标准误（决定脚本第 100 行起）。它只反映文档抽样，不进规则。

**未采纳**：A 的换种子臂。16:00 决定保持三臂和 GPU 时间不变。

**测试**：单元/test_near_line_flags_every_threshold。

## D4 规则只优化英文 —— 写进设计说明第七节，代码不变

## C1、C2 DataDecide 转换 —— 本次未做

不在接力 v2 和两个脚本的范围内。正式比较之前，由主智能体按 16:00 登记的要求，给 check_1415_ddconv.py 补反向对照、断言和 2048 截断检查。接力不依赖它。

## 主智能体 19:xx 补充的三点（红队 rt_check_1820.md 第 3、12 条）

### 1. 磁盘账

- 设计说明第十一节改为红队自下而上的逐项账，分开写实测（4,288 MiB、2,013 MiB、18:25 剩 32G）、规则（保留设置）和假设。
- 推算结果：阶段 1 末约 28.1 GiB → 三臂后约 22.2 → 退火存盘最低约 7.9 → 稳态约 12.1 → avg_last4 后约 10.1 GiB。不含导出、lm-eval 缓存、inductor 缓存。
- 原来那句"16:15 的估算 0.5–1 GB 没算三臂"已删除，并注明该估算复现不出来、已作废。

### 2. 运行期间的磁盘闸门（新增 RUN_STOP_FREE_GB=6，relay.env）

**改法**：
- 校验：必须是正整数，且小于 MIN_FREE_GB（lib 第 209-210 行）。
- run_stage（第 136-196 行）在每臂和退火运行期间每 10 秒读一次数据盘剩余（第 158-176 行；21:35 起按 I2 修改）：
  - 正在写检查点时不判，避免被存盘瞬间的低点误触；21:35 起只认 3 分钟内有写入的 step_*.tmp，残留的旧 .tmp 不再让闸门失效（I2 a）；
  - 连续两次低于阈值，就给 lm05b.train 进程发 SIGTERM：train.py 在这一步后存盘，写状态 stopped，run_train.sh 得到 3，不重试；21:35 起闸门触发后保持有效，必要时再发（I2 b）；
  - 这时返回码为 2（第 188-192 行）。
- 臂（第 379-380 行）和退火（第 433 行）遇到返回码 2，都把状态记为停下，提示"腾出空间后重启接力"。
- 重启后续训：
  - 退火由已有的 R5 规则续训（第 416-421 行；21:35 起配置检查为 bad 的退火不续训，见 M3）；
  - 臂只在状态记录为 disk_stopped 时续训（第 359-364 行）；
  - 其他外来目录仍停下。
- 平均之前也检查（第 441-443 行）：低于阈值就不平均，停下；重启后退火不重跑，直接平均。
- 接力从不删除任何检查点或数据。
- 阈值取 6：退火自己的最低点约 7.9 GiB，正常运行不会触发；低于 6 时，停下所需的那个检查点（4.2 GiB）仍写得下。

**测试**：模拟/disk_anneal、模拟/disk_before_avg、模拟/disk_arm，都在 4 GiB 的 tmpfs 上，剩余空间真实下降，每个用例都含"腾空间后重启"的第二步。另有单元/test_settings_*（非法阈值）。

### 3. 每臂在 32 篇干净英文文档上的比特/字节：只作描述，不进决策规则，规则未改

**改法**：
- eval_dedup_en.py 新增 clean32（第 374 行起）：
  - 文档：did201.json 的 sel_clean[:32]，即 14:15 起与参照模型比较的那 32 篇；
  - 字节：所打分 token 解码后文本的 UTF-8 字节，与 check_1415_ddconv.py 相同；
  - 找不到 did201.json 或 maxlen 不一致时，不报告并写明原因，其余结果不受影响。
- 决定脚本只把它抄进 descriptive（第 154-166 行，21:35 起还有相对 step_00022889 的降幅，见 I1），规则不读它。

**测试**：
- 合成数据上与独立算法逐字节一致（9,051 字节，相差 < 1e-6）。
- 单元/test_clean32_is_descriptive_only：三组不同的值（含缺失），决定完全相同。

## 其他

- 退火的数据只能来自 lib data_of('anneal', ·)。
- eval_dedup_en.py 的 13-gram 成员判定改用对已排序集合的 searchsorted（第 96 行 member），结果与 np.isin 相同（已核对），在 370 万个 n-gram 的规模上每次调用快约 20 倍。
- 接力自己调用的 Python 不写 __pycache__，训练进程的环境不变。
