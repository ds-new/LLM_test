# 接力 v2 与两个新脚本的测试记录（12-28，容器内）

## 〇、21:35 修改后的复核（红队 rt_relay_v2_2050.md：I1、I2、M1–M9）

改完之后，下面各项都在定稿文件上重跑过（SHA256SUMS 登记的版本）。容器在 22:08 和约 22:30 各重启过一次，重启前没跑完的模拟用例都已重跑，每个用例的结果在结束时单独写盘（sim2/res_cases/）。
- 模拟分两批跑，两批的交付文件逐字节相同：save_dip、stale_tmp、resignal_retry、resignal_lost 在 22:33–22:45 跑，其余 30 个在 22:48–23:28 跑。两批之间只改了模拟器自己：收尾时只结束带 SIM_DIR 的进程（容器是共用的），以及 lock_after_kill 里一处把 pid 当字符串比较的判定错误。
- 单元、部署和 P5 测试在模拟全部结束后（23:31）依次跑。模拟运行期间不跑它们：两边都会起命令行带 launch_stage1_v3.sh 或 lm05b.train 的进程，会互相干扰。22:38 曾因此误报过一次单元测试失败（模拟器收尾时结束了单元测试起的替身 launcher），与接力代码无关。

| 测试 | 结果 |
|---|---|
| 接力单元测试 tests/test_relay_v2.py | 39 passed in 4.97s |
| P5 代码测试 code_tests/test_v31_p5.py（v3.1 代码副本，CPU） | 3 passed in 49.21s |
| 部署测试 deploy/test_deploy_gated.py | 8 passed in 0.57s |
| 接力模拟（全部用例加新用例） | 34 个用例，40/40 项检查通过 |

新增和改了预期的用例（详见第一节的表）：

| 条目 | 用例或测试 |
|---|---|
| I1 先给 step_00022889 打分、每臂跑完就打分、A 的降幅进 warnings | 模拟/normal（顺序、降幅 1.50%、无警告）、模拟/drop_below（0.58%，B 启动前已有警告）、模拟/selection_fails（unavailable）；单元/test_s1_drop_is_descriptive_only、单元/test_clean32_drop_records_the_warning |
| I2 a 只在 .tmp 新鲜时跳过 | 模拟/save_dip（存盘期间跳过读数，从不误触）、模拟/stale_tmp（旧 .tmp 不再挡住闸门）；单元/test_saving_only_while_a_tmp_is_fresh |
| I2 b 闸门保持有效、再发信号、新 worker 满 60 秒也发、输出入状态文件 | 模拟/resignal_retry、模拟/resignal_lost、模拟/disk_anneal、模拟/disk_arm；单元/test_signals_respect_age_and_record |
| I2 c 运行中途按间隔存盘 | sim2/fake_train.py 的 live 模式；模拟/save_dip、stale_tmp、resignal_retry、resignal_lost 都用它 |
| M1 不继承启动 shell 的变量，记一次环境 | 模拟/normal；单元/test_state_helpers_env_lock_append |
| M2 子进程不持锁，拿锁失败列出持锁者 | 模拟/lock_after_kill、模拟/double_start；单元/test_state_helpers_env_lock_append |
| M3 配置检查为 bad 就停下，不续训 | 模拟/config_watch（两步） |
| M4 退火已开始就沿用决定、不重新打分 | 模拟/disk_anneal 第二步、模拟/disk_before_avg 第二步 |
| M5 REP_TARGET_PASSES 启动时冻结 | 模拟/env_changed |
| M6 预检 3 线程、演练不碰 GPU | 模拟/normal（python 桩记下的环境） |
| M7 按登记步数平均，缺一个就停 | 模拟/avg_missing、模拟/normal、模拟/save_dip；单元/test_avg_ckpts_uses_the_registered_steps |
| M8 README 第 28 行 | 单元/test_r12_files_are_comment_only_and_without_the_residue（新加：任何 run_train.sh 命令都不带 AUTO_SHUTDOWN=1） |
| M9 选择失败要显式 | 模拟/selection_fails、模拟/normal（4 次打分都带 --require-cache） |

eval_dedup_en.py 和 overlap_score4_1820.py 没有改动，第三、四节的结果仍然有效。

**环境**：
- 容器 CPU 2 核，15 GB 内存，没有 GPU。
- Python 3.13.18，torch 2.8.0（CPU），numpy 2.5.3，pytest 9.1.1，transformers 5.27.1，tokenizers 0.23.3。
- 没连实例，没联网，没装任何包。

**测试材料**：都在 /tmp/relay_v2_tests/。
- rt1415_copy/ 是 /tmp/rt1415 的原样复制。
- 新写的桩和用例在 sim2/、deploy/、dedup/。
- 交付文件只在 agents/ 和 agents/relay_v2/ 下。

## 一、接力模拟：relay_after_stage1_v2.sh 原样运行

**搭建**（sim2/build_root.py）：每个用例搭一个新的"假实例"，用符号链接挂到 /root/autodl-tmp。
- 接力脚本、relay_lib.py、ab_decide_v2.py、deploy_v31_gated.py、configs/、code_tests/、tests/、r12/ 与交付文件逐字节相同，不做任何 sed 替换。
- 只改 relay.env 里的等待时间：WAIT_POLL_S=2、GPU_FREE_WAIT_MIN=1、DEDUP_TIMEOUT_MIN=1、SELECT_TIMEOUT_MIN=2。
- 七个磁盘用例（disk_anneal、disk_before_avg、disk_arm、save_dip、stale_tmp、resignal_retry、resignal_lost）另设 MIN_FREE_GB=3、RUN_STOP_FREE_GB=2，并把整个假实例放在 4 GiB（save_dip 为 5 GiB）的 tmpfs 上，剩余空间是真实下降的。

**用真的部分**：
- 运行中的代码用 v3 之前的版本（/home/claude/lm05b_acap，即阶段 1 正在跑的代码）。
- 真实的 patch_v31 和两阶段部署。
- 部署后真实的 v3.1 run_train.sh：重试、状态文件、"[run] exit status" 行。
- 真实的 check_data、train.config_changes（演练和假训练里都用它）、R12 替换。

**用桩的部分**：
- venv 里的 python（sim2/stubs/python）把以下调用换成假的：
  - torch.distributed.run → sim2/fake_train.py：
    - 用部署后的代码解析配置、覆盖项和 config_changes，打印的配置检查行和状态文件与 train.py 相同；
    - 起两个命令行是 `python -u -m lm05b.train ...` 的 worker（与实例上一样，供锚定模式和 SIGTERM 路径使用）；
    - 收到 SIGTERM 就在这一步后存盘、写 stopped；
    - 检查点先写 step_N.tmp 再改名，可写真实字节；
    - live 模式（21:35 新增，I2 c）：假训练自己按步推进，按 train.py 的网格在运行中途存盘，执行与 train_utils 相同的保留规则（keep_last、keep_optim、KEEP），存盘可以放慢；还能造一个 1 小时前的残留 .tmp；
    - worker 可以模拟"第 0 次尝试没装信号处理"和"丢掉第一个 SIGTERM"。
  - pytest：设 SIM_REAL_PYTEST=1 时跑真的；avg_ckpt（与真实 CLI 一样接受 --ckpts）；torch.cuda.device_count；eval_dedup_en.py → sim2/fake_dedup.py（--select-only 写出缓存文件；--require-cache 而缓存不在时退出 3；输出带检查点 meta 里的步数和 32 篇的 bits/byte，step_00022889 也能打分）。
  - 桩 python 把每次调用连同 CUDA_VISIBLE_DEVICES、OMP_NUM_THREADS 记进 trace，用来核对 M1、M6。
- nvidia-smi：读一个文件。
- shutdown：被调用就记下来。

**替身 stage-1 launcher**：
- 命令行就是真的 `bash scripts/launch_stage1_v3.sh`，睡若干秒后写出带 KEEP 的 step_00022889 和 exit status 0。
- 它的父进程不回收它，所以结束后成为僵尸，与实例上 PID 1 不回收孤儿时的情况一样。

**数据**：meta.json 用实例上的 token 数（fineweb_edu 6.33B、zh 3.0B、code 1.91B、finemath 2.73B、wiki 2.102B、fineweb_edu_score4 0.992B 分 9 个稀疏分片、zh_score4 1.439B、code_anneal 1.383B、finemath4 0.649B）。

**定稿代码的完整一轮结果**：34 个用例，40/40 项检查通过；未跑的用例：无。

| # | 用例 | 情形 | 预期 | 观察（cases.py 的原始判定输出） | 结果 |
|---|---|---|---|---|---|
| 1 | normal | 正常三臂；从带 AUTO_SHUTDOWN=1、CUDA_VISIBLE_DEVICES=1、MAX_RETRIES=5、OMP_NUM_THREADS=7、LOG_DIR、PYTORCH_CUDA_ALLOC_CONF 的 shell 启动；另有两个命令行带 lm05b.train / run_train.sh / launch_stage1_v3.sh 字样的常驻等待命令；stage-1 launcher 跑 40 秒后结束，且不被回收（成为僵尸） | 等 launcher 结束后部署；先给 step_00022889 打分，三臂各自跑完就打分，A 的 32 篇降幅记入状态文件；按规则 2 选 A、退火、按登记的 4 个步数平均；逐项核对见观察栏（含 I1、M1、M6、M7、M9） | rc 0, phase done, decision ('anneal', 'A'), anneal launches 1 with anneal_mix.yaml: True; ok arms launched once each, MAX_RETRIES=1, run names and data configs right; ok anneal launched with run_train.sh's default retries; ok R1: AUTO_SHUTDOWN=1 in the starting shell never reaches a launch; no shutdown call; ok R2: lingering pattern-carrying commands did not block; none of the relay's own processes carried the patterns; ok deploy: all 9 files deployed; R12: both residues replaced; ok A_rep subset meta written with 1.6 expected passes, 63-97M tokens, 9 shard prefixes; re-verified after stage 1; ok data gates: A and B at 6B / 2.5 passes, A_rep at the arm budget with 1.3-2.0 passes on the subse | 通过 |
| 2 | arep_wins | A_rep 在 E、M5 和每个领域都最好 | 仍选 A（A_rep 不能被选） | rc 0, phase done, decision ('anneal', 'A'), anneal launches 1 with anneal_mix.yaml: True, reason rule 2: E(A_rep)-E(A) = -0.0200 <= 0.002 | 通过 |
| 3 | arep_worse_b | A_rep 比 A 差 0.006，B 在两条护栏内 | 选 B，退火用 anneal_ab_B.yaml | rc 0, phase done, decision ('anneal', 'B'), anneal launches 1 with anneal_ab_B.yaml: True | 通过 |
| 4 | b_fails | B 每次尝试都崩溃 | B 跑两次（MAX_RETRIES=1）后记为 failed，跳过；以 A 完成 | rc 0, phase done, decision ('anneal', 'A'), anneal launches 1 with anneal_mix.yaml: True, B launches 2, B outcome failed | 通过 |
| 5 | arep_fails | A_rep 崩溃 | 跳过；规则 1：选 A 并标记 | rc 0, phase done, decision ('anneal', 'A'), anneal launches 1 with anneal_mix.yaml: True, A_rep has no valid result (outcome failed; no metrics.jsonl): no repet | 通过 |
| 6 | a_fails | A 崩溃 | B、A_rep 不再启动；规则 3：用 A 跑退火 | rc 0, phase done, decision ('anneal', 'A'), anneal launches 1 with anneal_mix.yaml: True, B/A_rep launches 0/0 | 通过 |
| 7 | a_anneal_fail | A 崩溃，退火也崩溃 | 退火按 run_train.sh 默认重试 3 次后，停在退火 | rc 1, stopped: the anneal did not finish (no '[run] exit status 0' in anneal.log; anneal.log; run_train.s, anneal attempts 3 | 通过 |
| 8 | a_nan | A 跑完但终点评测含 NaN | 停下等人，不启动退火 | rc 1, stopped: decision: stop for a human: arm A finished but has no valid result (non-finite or non-positive BPB:  | 通过 |
| 9 | b_nan | B 含 NaN，同时 A_rep 显示重复有代价 | B 不合法，留在 A 并标记 | rc 0, phase done, decision ('anneal', 'A'), anneal launches 1 with anneal_mix.yaml: True, E(A_rep)-E(A) = +0.0060 > 0.002 but B has no valid result (non-finite or non-pos | 通过 |
| 10 | dedup_timeout | A 的去副本打分挂住 | 超时（这里 1 分钟）被杀，E 对所有臂退回 val/en_web/bpb，照常完成 | rc 0, phase done, decision ('anneal', 'A'), anneal launches 1 with anneal_mix.yaml: True, score A {'ok': 'no', 'rc': '124', 'reason': 'timeout'}, E metric val/en_web/bpb | 通过 |
| 11 | dedup_garbage | A_rep 的去副本文件是日志行加 JSON | 按缺失处理，E 退回并标记 | rc 0, phase done, decision ('anneal', 'A'), anneal launches 1 with anneal_mix.yaml: True | 通过 |
| 12 | foreign_arm | 外来的 runs/a800x2_ab_B（没有终点评测）；第二步：挪走后重启 | 先停在 B 并说明原因；重启后 A 复用、不再启动，B、A_rep 照常跑完 | stopped: /root/autodl-tmp/runs/a800x2_ab_B exists and is not a finished arm B of this relay (/root/autodl-tmp/runs/a800 / rc 0, phase done, decision ('anneal', 'A'), anneal launches 1 with anneal_mix.yaml: True, A launches 1 | 通过 |
| 13 | foreign_anneal | 外来的 runs/a800x2_anneal | 停在退火前，不续训别人的退火 | stopped: runs/a800x2_anneal exists and is not this relay's anneal with mix A (its data sources [] are not [('en_web_edu | 通过 |
| 14 | launcher_gone | 启动接力时 launcher 早已退出 | 不等待，直接做结束判断，照常完成 | rc 0, phase done, decision ('anneal', 'A'), anneal launches 1 with anneal_mix.yaml: True | 通过 |
| 15 | env_changed | 等待期间把 relay.env 的 ZLOSS 从 1e-4 改成 1e-5、REP_TARGET_PASSES 从 1.6 改成 1.5 | 等待结束后重读并记录改动；所有臂和退火都用 z_loss=1e-5 加 allow_config_change；部署后的演练只列出 z_loss 一项；M5：REP_TARGET_PASSES 仍用 1.6（记警告），子集核对为 unchanged | rc 0, phase done, decision ('anneal', 'A'), anneal launches 1 with anneal_mix.yaml: True, changed {'ZLOSS': ['1e-4', '1e-5'], 'REP_TARGET_PASSES': ['1.6', '1.5']}, all launches with 1e-5 + allow: True, warning: REP_TARGET_PASSES changed during the wait (1.6 -> 1.5): igno | 通过 |
| 16 | config_watch | ZLOSS=1e-5（允许改配置），B 的启动另列出 model.gdn_a_max 的变化；第二步：不做修改直接重启 | 监视器给 B 的 lm05b.train 发 SIGTERM，B 存盘后停下（状态 3，不重试）；M3：系统性问题，接力停下等人，B 记为 config_stopped，A_rep 和退火都不启动；重启也不续训 B | rc 1, stopped: arm B: unexpected config change in a launch (bad:model.gdn_a_max: 620.0 -> 0.0): it is systemic (every arm and; B: config_stopped / rc 1, stopped: /root/autodl-tmp/runs/a800x2_ab_B exists and is not a finished arm B of this relay (started, not finished): mo | 通过 |
| 17 | gpu_busy | 阶段 1 结束后 GPU 0 显存被占（进程表为空） | 等满 GPU_FREE_WAIT_MIN（这里 1 分钟）后停在部署之前 | stopped: GPUs or training processes not idle after stage 1 for 1 min: GPU: GPU 0 70000 MiB | 通过 |
| 18 | preflight_fails | 启动时预检的 CPU 测试失败（阶段 1 还在跑） | 等待之前就停下，代码没被改 | stopped: preflight (start): CPU tests failed on the start copy (pre_start_pytest.log) | 通过 |
| 19 | v1_running | v1 接力持有它的锁 | v2 拒绝启动 | stopped: the v1 relay (relay/relay_after_stage1.sh) holds its lock: stop it first (holders: 14139 s | 通过 |
| 20 | double_start | v2 已在运行时再启动一个 | 第二个立刻退出（flock），并列出持锁进程（M2） | [relay_v2] another relay v2 holds relay_v2/relay.lock: not starting. Processes holding it: / 14154 bash relay_after_stage1_v2.sh / 14198 bash relay_after_stage1 | 通过 |
| 21 | selection_slow | 部署后后台去副本子集缓存还没建完 | 给 step_00022889 打分之前等它，记下返回码 | rc 0, phase done, decision ('anneal', 'A'), anneal launches 1 with anneal_mix.yaml: True, selection {'pid': '14394', 'cache': '/root/autodl-tmp/lm05b_agents/dedup_en_sel_1820.npz', 'started': '2026-12-28 15:11:15', 'rc': '0'} | 通过 |
| 22 | idle_marker | agents/ARM_IDLE_SHUTDOWN 存在（watchdog 会在接力结束 30 分钟后关机） | 拒绝启动，什么都不动 | stopped: agents/ARM_IDLE_SHUTDOWN exists: the watchdog would power the machine off 30 min after the relay end | 通过 |
| 23 | disk_anneal | 退火期间数据盘剩余跌破 RUN_STOP_FREE_GB（4 GiB 的 tmpfs，阈值缩成 2 GiB，退火运行中出现 2.2 GB 文件）；第二步：删掉该文件后重启 | worker 满 60 秒时收到 SIGTERM，退火存一个检查点后停下（状态 3，不重试），接力停下，什么都不删；重启后沿用原决定、不重新打分（M4），从这个检查点续训并完成 | stopped: the anneal: the data disk fell below 2 GiB (1 GiB free); the run was stopped safely (checkpoint saved, no retry, nothing deleted). Free space (the rel; anneal launches 1; checkpoints and filler kept: True / rc 0, phase done, decision ('anneal', 'A'), anneal launches 2 with anneal_mix.yaml: True, anneal launches 2, resumed from 22890: True, decision kept True, new scores 0 | 通过 |
| 24 | disk_before_avg | 退火跑完时剩余低于阈值；第二步：腾空间后重启 | 不做平均，停下；重启后退火不重跑，直接平均 | stopped: data disk has 1 GiB free (< 2) before averaging: the anneal is finished in runs/a800x2_anneal; free space (the relay deletes nothi / rc 0, phase done, anneal launches 1 | 通过 |
| 25 | disk_arm | 臂 B 运行中剩余跌破阈值；第二步：腾空间后重启 | B 安全停下，接力停下；重启后 A 复用、B 从检查点续训、A_rep 照跑，完成 | stopped: arm B: the data disk fell below 2 GiB (1 GiB free); the run was stopped safely (checkpoint saved, no retry, nothing dele / rc 0, phase done, decision ('anneal', 'A'), anneal launches 1 with anneal_mix.yaml: True, B launches 2 | 通过 |
| 26 | drop_below | I1：A 臂在 32 篇上只比 step_00022889 低 0.58% | B 启动之前写入 warnings.A_drop_below_1pct；决定与 normal 相同 | rc 0, phase done, decision ('anneal', 'A'), anneal launches 1 with anneal_mix.yaml: True, warning True, drop 0.005813953488372103, recorded before B: True | 通过 |
| 27 | selection_fails | M9：后台建选择缓存失败 | 记 warnings.dedup_selection；所有打分带 --require-cache 明确失败（rc 3）；E 退回 val/en_web/bpb；A 的降幅记为 unavailable | rc 0, phase done, decision ('anneal', 'A'), anneal launches 1 with anneal_mix.yaml: True, score rcs ['3', '3', '3', '3'], warnings ['A_drop_unavailable', 'dedup_selection'] | 通过 |
| 28 | save_dip | I2 a、c：退火边训边存盘（live 模式），每次存盘让剩余跌到约 1.7 GiB（阈值 2），存完回到约 2.3 GiB；5 GiB tmpfs | 存盘期间不读数，闸门从不触发；完成，按登记的 4 个步数平均 | rc 0, phase done, decision ('anneal', 'A'), anneal launches 1 with anneal_mix.yaml: True, free during saves [1.72, 1.72, 1.72], after [2.3, 2.3, 2.3], readings {'taken': '2', 'skipped_while_saving': '10'}, average ['step_00027500', 'step_00028000', 'step_00028500', 'step_00028612'] | 通过 |
| 29 | stale_tmp | I2 a：一个 1 小时前留下的 step_00022896.tmp，同时剩余低于阈值 | 照常读数、触发，worker 满 60 秒收到 SIGTERM，状态 3，接力停下；残留的 .tmp 不动 | stopped: the anneal: the data disk fell below 2 GiB (1 GiB free); the run was stopped safely (checkpoint save; readings {'taken': '8', 'skipped_while_saving': '0'}; stale .tmp kept True | 通过 |
| 30 | resignal_retry | I2 b：第 0 次尝试的 worker 没装信号处理，SIGTERM 杀掉它们，run_train.sh 重试 | 重试的两个 worker 满 60 秒也收到 SIGTERM，状态 3，接力因磁盘停下；4 个 pid 都记在 signals | stopped: the anneal: the data disk fell below 2 GiB (1 GiB free); the run was stopped safely (check; attempts 2; signalled pids [30680, 30681, 30962, 30963] | 通过 |
| 31 | resignal_lost | I2 b：worker 丢掉第一个 SIGTERM | 再有两次低读数后重发，第一次尝试就停下 | stopped: the anneal: the data disk fell below 2 GiB (1 GiB free); the run was stopped safely (check; signal records 2: [[31649, 31650], [31649, 31650]] | 通过 |
| 32 | avg_missing | M7：退火完成但登记的 27500 检查点不在 | 不拿别的检查点顶替，停下等人并写明 step_00027500 | stopped: stop for a human: the registered average needs the anneal checkpoints 27500 28000 28500 28612: /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00027500 lacks DONE | 通过 |
| 33 | lock_after_kill | M2：后台选择缓存还在跑时杀掉接力的 bash，再启动一个 | 选择任务不持锁；新接力拿到锁并开始 | selection processes alive 2, lock holders '', second relay started: True | 通过 |
| 34 | real_pytest | 两次预检都跑真实的 CPU 测试：v3.1 叠在 v3 之前的代码副本上，加 P5 测试和接力单元测试 | 两次都通过，照常完成 | rc 0, phase done, decision ('anneal', 'A'), anneal launches 1 with anneal_mix.yaml: True; code tests {'start': '11 passed in 143.23s (0:02:23)', 'post': '11 passed in 149.87s (0:02:29)'}; relay tests {'start': '39 passed in 5.19s', 'post': '39 passed in 4.60s'} | 通过 |

**模拟中发现并已修正的接力缺陷**：
- 已退出但未被回收的 launcher（僵尸进程）的 /proc/PID/stat 仍在、起始时间不变，接力会永远等待。
- 修正：状态 Z/X 算作已退出（relay_after_stage1_v2.sh 的 proc_start，relay_lib.py 的 proc_table）。
- 单元测试 test_procs_skips_a_zombie_launcher 覆盖此处；替身 launcher 在每个等待用例里都会成为僵尸。

**测试工具自身的问题**（已修正，不涉及接力）：
- 按 run_name 计数时，`a800x2_ab_A` 也匹配到了 `a800x2_ab_A_rep`。
- 替身 launcher 只跑 8 秒时，启动预检还没做完它就结束了，接力因此正确地走了"已退出"分支；改成 40 秒后才测到等待路径。

## 二、接力单元测试（relay_v2/tests/test_relay_v2.py；接力两次预检时也在实例上跑）

```
PASSED test_normal_three_arms_no_repetition_cost_gives_A
PASSED test_repetition_costs_and_B_passes_gives_B
PASSED test_A_rep_best_everywhere_still_gives_A_or_B
PASSED test_repetition_costs_but_B_fails_a_guard_gives_A_flagged
PASSED test_B_failed_is_skipped
PASSED test_A_rep_failed_is_skipped
PASSED test_A_failed_falls_back_to_rule_3
PASSED test_A_finished_with_non_finite_eval_stops_for_a_human[nan]
PASSED test_A_finished_with_non_finite_eval_stops_for_a_human[inf]
PASSED test_A_finished_with_non_finite_eval_stops_for_a_human[-1.0]
PASSED test_A_finished_without_final_eval_stops_for_a_human
PASSED test_nan_in_B_or_A_rep_is_skipped_and_nan_dedup_falls_back
PASSED test_unreadable_dedup_files_count_as_missing
PASSED test_dedup_document_sets_must_match
PASSED test_near_line_flags_every_threshold
PASSED test_stale_records_at_other_steps_and_garbage_lines_are_ignored
PASSED test_fuzz_choice_is_never_A_rep
PASSED test_decision_cli_is_deterministic
PASSED test_clean32_is_descriptive_only
PASSED test_s1_drop_is_descriptive_only
PASSED test_clean32_drop_records_the_warning
PASSED test_saving_only_while_a_tmp_is_fresh
PASSED test_signals_respect_age_and_record
PASSED test_avg_ckpts_uses_the_registered_steps
PASSED test_state_helpers_env_lock_append
PASSED test_data_of_never_gives_A_rep_to_the_anneal
PASSED test_settings_compare_numbers_as_numbers
PASSED test_anchored_patterns
PASSED test_procs_finds_a_live_launcher_and_its_start_time
PASSED test_procs_skips_a_zombie_launcher
PASSED test_gpu_state_reads_a_stub_nvidia_smi
PASSED test_log_verdict
PASSED test_rep_subset_size_passes_and_file
PASSED test_rep_subset_loads_with_the_real_token_source
PASSED test_gate_json
PASSED test_run_state
PASSED test_deploy_table_equals_deploy_v31_sh
PASSED test_r12_files_are_comment_only_and_without_the_residue
PASSED test_relay_configs
============================== 39 passed in 4.97s ==============================
```

覆盖内容：
- **决定规则**：
  - 三臂正常、A_rep 处处最好、重复有代价且 B 过护栏、B 不过护栏（en_web、M5 两种）；
  - B 失败、A_rep 失败、A 失败（规则 3）、A 含 NaN/inf/负值或缺终点评测时停下；
  - B 或 A_rep 含 NaN、去副本值为 NaN 或文件读不出时退回；
  - 文档集合不一致、接近线标记、其他步数的记录和坏行；
  - 300 组随机输入的结果只能是 A/B/停下；
  - 命令行运行两次结果逐字节相同；
  - 32 篇只作描述：这些数值无论怎么变，决定都完全相同；
  - 21:35 新增：A 相对 step_00022889 的降幅也只作描述（五种 S1 文件，决定完全相同，与 lib 的读数一致）。
- **映射与配置**：data_of 拒绝把 A_rep 用于退火。
- **设置**：数值比较，以及 RUN_STOP_FREE_GB 必须小于 MIN_FREE_GB 等非法值。
- **进程**：锚定模式（含红队 pgrep_demo2 的等待循环）、活的 launcher 和僵尸 launcher、nvidia-smi 桩（空闲、进程表、只有显存、失败、不存在）。
- **21:35 新增**：
  - clean32-drop 写入和清除 warnings.A_drop_below_1pct / A_drop_unavailable；
  - saving：新鲜的 .tmp 算存盘，1 小时前的不算，重写后又算；
  - 发信号的纯函数：年龄不满 60 秒不发，--only-new 不重发，pid 被复用时按起始时间区分（不真发信号：实例上的预检在阶段 1 训练期间跑这些测试）；
  - 登记的平均步数等于退火网格的最后 4 个，缺 27500 时报错；
  - env-record 不记密钥和地址类的值，lock-holders 找到持锁进程，append --keep 截断。
- **其他**：
  - log_verdict；
  - A_rep 子集 meta（9 个大小不一的分片得 1.600 遍，并用真实 TokenSource 和 check_data 读它）；
  - gate-json；
  - run-state；
  - 部署哈希表与 deploy_v31.sh 逐项相同；
  - R12 文件只改注释（YAML 解析结果与 lm05b_v31 原文件相同）；
  - 三个 A/B 配置。

## 三、agents/eval_dedup_en.py：合成数据测试（dedup/）

**数据**（dedup/build_synth.py）：真实的 lm05b 分词器训练和 prepare 流程，造出 9 个源。
- fineweb_edu 用 9 个输入文件，验证集取第一个文件的前 200 篇。
- fineweb_edu_score4 的输入是其中 7 个共享文件加 2 个独有文件，按 int_score ≥ 4 过滤。
- 注入的副本：
  - 验证文档的完全副本：放进独有文件 u0（只在退火源里）、共享文件 part5（阶段 1 和退火都有）、wiki；
  - 近似副本：改中间一个词，放进 u1。
- 用真实 lm05b.train 训练出一个小检查点。

**结果**：
- **选择缓存**（check_selection.py）：
  - 145 篇评测范围内的验证文档。
  - 找到的完全副本正好是落在范围内的注入文档，来源位也对：
    - 第 17、120 篇在 fineweb_edu 和 score4 里（共享文件 part5）；
    - 第 33、60 篇只在 score4 里；
    - 第 77 篇在 wiki 里。
  - 第 5 篇不在范围内，或不足 32 token，按规则不算。
  - 13-gram 比例：完全副本都是 1.0；近似副本 0.698、0.750、0.729；其余 140 篇全是 0。
- **预筛位图宽度**：2^12 与 2^30 两种宽度结果逐项相同。
- **成员判定改写**：改用 searchsorted 后，与按原写法（np.isin）重建的缓存逐项相同。
- **打包打分**（check_alone.py）：与逐篇单独打分（did201 的做法，CPU fp32）对照。
  - 145 篇里 NLL 的最大相对差 1.38e-07，字节数和 token 数无一不符。
  - 由 per_doc 重算的 en_dedup_bpb 与报告值相差小于 1e-12。
- **输出位置**：stdout 只有 "[model] attention backend sdpa, GDN backend torch" 一行，JSON 只在 --out 里。
- **失败路径**：
  - 没有缓存又加了 --require-cache：退出码 3，不写输出。
  - 缓存文件损坏：重建；打分模式只建完全副本部分。
  - 某个源的 meta.json 变了（指纹变化）：重建。
  - 检查点不完整（缺 DONE）：退出码 1，不写输出。
  - 两个进程同时建缓存：一个建，另一个等锁后直接复用（"built by another process"）。
- **两个检查点**（60 步与续训到 80 步）：
  - doc_set_sha256 相同；
  - ab_decide_v2 读真实输出时用 en_dedup_bpb；
  - 配对标准误 0.00047，对应差值 -0.0026。
- **clean32**（check_clean32.py）：
  - 按 check_1415_ddconv.py 的做法独立计算（逐篇单独打分 + 解码文本字节），结果是 1.066898 bits/byte、9,051 字节，与脚本完全一致。
  - 没有 did201.json 时 clean32 为 null 并写明原因，en_dedup_bpb 不变。
  - maxlen 不一致时不报告并写明原因。

## 四、agents/overlap_score4_1820.py：合成数据测试（dedup/check_overlap.py）

用同一套合成数据。由原始文本独立推出"应有的重叠"：
- score4 的 train 文档 = score4 输入里 int_score ≥ 4 的文本，去掉 val 的 50 篇；
- 只计 ≥ 32 token 的文档，看文本是否在 fineweb_edu 的 train 里。

- 应有的重叠：1317 篇（≥ 32 token），其中 841 篇有副本，占文档 63.86%、token 63.54%。
- 脚本输出：1317、841、0.6386、0.6354，与之完全一致（check_overlap.py PASSED）。
- 按分片：train_00000_000 有 462 篇，重叠 100%；train_00001_000 有 615 篇，重叠 61.6%；train_00002_000 有 240 篇，重叠 0%。前缀与独有文件的边界落在第二个分片里。
- A_rep 子集：用 relay_lib.py rep-subset 在合成切片上写出，结果是 1.600 遍、120 个窗口。完整落在其中的 222 篇文档里，81.5% 有副本。
- 一行摘要正常打印，JSON 原子写入。

## 五、P5 代码测试（relay_v2/code_tests/test_v31_p5.py）

- 单独运行（v3.1 代码副本，21:35 修改后重跑）：3 passed in 49.21s（2 核，nice 19）。
  - QK 衰减用例用 lr_mult_scalar=0.5，衰减因子为 1 - 3e-3·0.5·0.25·0.5；同时断言它不等于"忘了乘 lr_mult_scalar"的那个值。
  - gloo 用例：2 个 rank，每 rank 每步 2 个微批，在 rank 1 的第 3 次训练态 token_nll 处注入异常。结果：按源统计只记了第 1 步；两个 rank 都打印"turned off"并跑完；第 6 步权重与不注入时逐位相同。
  - R11 用例：用真实训练循环，先跑 8 步的阶段 1，再分支 6 步。val/*、diag/* 和检查点都只出现在第 14 步，stage_start 为 8。
- 变异测试：把 train.py 的衰减量改成不乘 lr_mult_scalar 之后，test_qk_gain_decay_uses_lr_mult_scalar 失败，而 test_v31.py 原有的 QK 用例照样通过。随后恢复原文件，哈希 bc5f138b2b11ead7。
- 在接力模拟 real_pytest 里，两次预检都在代码副本上跑了 test_train_e2e、test_v31 和这 3 个用例：code tests {'start': '11 passed in 143.23s (0:02:23)', 'post': '11 passed in 149.87s (0:02:29)'}; relay tests {'start': '39 passed in 5.19s', 'post': '39 passed in 4.60s'}。

## 六、部署测试（deploy/test_deploy_gated.py，对真实代码树的副本）

```
PASSED test_from_running_code_then_rerun
PASSED test_from_v3_and_mixed
PASSED test_tampered_refuses_and_changes_nothing[code]
PASSED test_tampered_refuses_and_changes_nothing[tree]
PASSED test_failure_while_writing_changes_nothing
PASSED test_failure_while_moving_is_reported_partial_and_a_rerun_completes
PASSED test_gate_refuses_when_gpu_busy
PASSED test_gate_unknown_without_nvidia_smi
============================== 8 passed in 0.57s ===============================
```

各用例的含义：
- 从运行中代码部署：部署了 9 个文件，orig/ 里的 8 个与原文件相同，run_train.sh 保持 755，没有残留的 .new；重跑时 9 个都显示 already。
- 从 v3 部署：4 个 already。混合版本：能补齐。
- 改过的代码文件或改过的 tree 文件：拒绝，代码一个字节都不变，也不建 orig/。
- 写 .new 时注入"磁盘满"：退出码 1，代码不变，不留 .new。
- 替换第 4 个文件时注入"磁盘满"：退出码 3，报告 "PARTIALLY DEPLOYED" 并说明要重跑；重跑后补齐，其中 3 个 already。
- 闸门：显存被占（进程表为空）时拒绝；找不到 nvidia-smi 时拒绝（"nvidia-smi failed"）。两种情况代码都不变。

## 七、主智能体 19:xx 补充的三点（红队 rt_check_1820.md 第 3、12 条）

1. **磁盘账**：设计说明第十一节换成红队自下而上的账，标明实测、规则和假设；"0.5–1 GB"那句已删除并注明作废。这一项是文档，没有测试。
2. **运行期间的磁盘闸门 RUN_STOP_FREE_GB=6**：见第一节的 disk_anneal、disk_before_avg、disk_arm 三个用例（在真实 tmpfs 上），21:35 又加了 save_dip、stale_tmp、resignal_retry、resignal_lost（I2），以及单元测试的设置校验。检查的内容：
   - 停下时有存盘、不重试，什么都不删（停后的检查点、填充文件、阶段 1 与各臂的检查点都还在）；
   - 腾出空间后重启能续训或直接平均。
3. **每臂 32 篇干净文档的比特/字节只作描述**：
   - eval_dedup_en.py 的 clean32 与按 check_1415_ddconv.py 做法独立算出的值相同（第三节）；
   - ab_decide_v2.py 只把它抄进 descriptive，单元测试 test_clean32_is_descriptive_only 证明它不影响决定；
   - 规则没改。

## 八、没能验证的

- GPU 路径：
  - eval_dedup_en.py 在 GPU 上 bf16 打分（flash/fla 内核），只在 CPU 上测了 fp32；
  - 打包打分与逐篇打分的一致性在 GPU 上应在 bf16 噪声以内，未实测。
- 真实数据规模下的耗时，按算法估算：
  - 选择缓存（约 20B token 的完全副本加 13-gram 扫描）约 35–60 分钟，单线程，nice 19，空闲 I/O；
  - 每臂打分约 2–3 分钟（约 3M token）。
- 实例上 AutoDL 容器里 nvidia-smi 的真实输出、PID 1 是否回收孤儿进程、实际可用磁盘、实例上 CPU 测试的耗时（容器 2 核约 130 秒）。
- 真实的 torchrun 和 train.py 对 SIGTERM 的反应：train.py 的代码路径已读过，SIGTERM 后存盘、写 stopped；实际行为用假训练代替了（红队已用真实组件测过这一条）。
- I2 的"满 60 秒才发"假定实例上 worker 启动后 60 秒内已装好信号处理（train.py:193，在导入 torch、lm05b 和 init_process_group 之后）。实例上这段时间没有量过；若超过 60 秒，最坏情形是那次尝试被杀、run_train.sh 重试，重试的 worker 仍会被发信号。
- step_00022889 在 GPU 上的打分与各臂同一路径，同样没在 GPU 上实测。
- 实例上 did201.json 的内容（clean32 依赖其中的 sel_clean 和 maxlen=1024）。

## 九、怎么重跑

```
# 接力单元测试（实例上由接力自己跑；容器里加两个环境变量做与原文件的对照）
cd agents/relay_v2 && LM05B_CODE=/home/claude/lm05b_v31 LM05B_V31_TREE=/home/claude/lm05b_v31 python3 -m pytest -q -p no:cacheprovider tests
# 接力模拟（全部或指定用例；会临时把 /root/autodl-tmp 链到用例目录，结束时删掉链接）
cd /tmp/relay_v2_tests/sim2 && python3 cases.py [用例 ...]
# 部署
cd /tmp/relay_v2_tests/deploy && python3 -m pytest -q -p no:cacheprovider test_deploy_gated.py
# P5（复制到 v3.1 代码副本的 tests/ 下）
python3 relay_v2/relay_lib.py copy-code /home/claude/lm05b_v31 /tmp/x && cp relay_v2/code_tests/test_v31_p5.py /tmp/x/tests/ && cd /tmp/x && PYTHONPATH=/tmp/x python3 -m pytest -q tests/test_v31_p5.py
# eval_dedup_en / overlap 的合成数据：dedup/build_synth.py，然后 check_selection.py、check_alone.py、check_clean32.py、check_overlap.py
```
