# 红队复审：接力 v2、eval_dedup_en.py、overlap_score4_1820.py（12-28 20:50–21:35，只读）

**结论：改完再启动。** 没有阻断项：现版本不会关机、不会删数据（只删各臂终点的 optim.pt，已登记），不会在 GPU 被占时启动、不会重复启动，也不会续训外来目录，A_rep 不可能被选中。但有 2 条重要问题，改动都很小，离 12-29 18:00 的期限还有约 20 小时：
1. 20:10 登记的"A 臂降幅低于 1.0% 立刻告诉用户"在接力里没有接上（I1）。
2. 19:50 要求的运行期磁盘闸门有两处盲区，我在真实的 run_train.sh 加 torchrun 上复现了其中一处（I2）。

如果来不及改，现版本也可以启动，条件是：I1 按下文改法 (b) 由主智能体在约 00:35 的检查里补做；I2 写进 decisions.md，作为已知缺口，并在每次检查时看数据盘剩余。

做法：
- 全程只在容器里，没碰实例，没用浏览器，被审文件一个字节都没改。
- 交付的 21 个文件与 relay_v2/SHA256SUMS 逐个核对，全部一致。
- 测试和模拟都在 /tmp/rt_relay_v2/ 下的副本上跑，nice 19，同时只跑一个。
- 对照依据：decisions.md 第 158 行（12-28 16:00）、第 164 行（12-28 20:10，含 19:50 补充），redteam/rt_deliv_1415.md，代码 /home/claude/lm05b_v31（v3.1）和 /home/claude/lm05b_acap（阶段 1 正在跑的代码）。

## 一、发现

严重程度：阻断 0 条，重要 2 条，次要 9 条。行号指 SHA256SUMS 登记的版本。

### I1（重要）"A 臂降幅低于 1.0% 立刻告诉用户"没有接上

- **文件**：relay_after_stage1_v2.sh:299-317；eval_dedup_en.py:374-406；ab_decide_v2.py:140-148。
- **现状**：
  - 接力只给三个臂打分，clean32 只算被打分的那个检查点。
  - 没有人在同一口径（GPU、bf16）下给 step_00022889 打 32 篇的分。
  - ab_decision.json 和 relay_status.json 里没有任何"低于 1.0%"的标记。
  - 打分在三臂全部跑完之后（约 04:15）才做，A 约 00:30 就结束了。
- **出错的情形**：
  - 约 00:30 A 跑完时，没有任何东西提醒要告诉用户。
  - 到 04:15 才有 A 的 clean32，基线却只有登记的 CPU fp32 数值（10000/14000/15000 步，没有 22889）。
  - 设计说明第四节自己写明 bf16 与 fp32 约有 1e-3 量级的差，约等于 1.0% 这条线（≈0.0086 bits/byte）的 12%。混用两种口径，结果正好落在线附近时会判反。
- **建议的改法**，二选一：
  - (a) 改接力：
    - 部署之后、A 之前，用同一条命令给 $S1 打一次分（`--ckpt $S1 --out $A/s1_22889_dedup.json`，GPU 约 3 分钟）。
    - 每臂打分挪进臂循环，臂一跑完就打。总时间不变，因为选择缓存在启动时就开始建，见第四节。
    - ab_decide_v2 在 descriptive 里加 `clean32_drop_rel_A = 1 − bpb(A)/bpb(S1)` 和 `A_drop_below_1pct`。规则不读它，补一个像 test_clean32_is_descriptive_only 那样的单元测试。
    - 接力把这个标记写进 relay_status.json 的 warnings，00:35 的检查一眼就能看到。
  - (b) 不改接力：
    - 约 00:35 时，主智能体用同一个 CPU fp32 脚本（check_1415_ddconv.py 那种逐篇打分），给 step_00022889 和 runs/a800x2_ab_A/ckpt/step_00023289 各打一次 32 篇。两个 model.pt 都在盘上，用 3 线程、nice 19，约 10–20 分钟。
    - 用这两个同口径的数判 1.0% 线，并登记用的是哪种口径。

### I2（重要）运行期磁盘闸门（RUN_STOP_FREE_GB=6）有两处盲区

- **文件**：relay_after_stage1_v2.sh:141-148；train_utils.py（v3.1）:73-76；run_train.sh（v3.1）:36-39。
- **盲区 1：残留的 step_*.tmp 会让检查一直跳过。**
  - 第 141 行只要 `$rd/ckpt/step_*.tmp` 存在就不检查。
  - save_checkpoint 只删除"本次要存的那一步"的 .tmp（train_utils:74-75）。一次存盘中途死掉（ENOSPC 或被杀）留下的 step_N.tmp 会一直留着，直到重试后的训练再次走到第 N 步。退火最多要等 500 步，约 2 小时。
  - 这段时间闸门完全不判，而这正是盘快满的时候。
- **盲区 2：只发一次 SIGTERM，之后闸门就失效。**
  - 第一次触发后 DISK_STOP 非空，第 141 行以后不再检查，也不再发信号。`lib stop-training` 的输出（pid 还是 "none"）也没有检查。
  - 以下情况中，SIGTERM 没有真正让训练停下：
    - 信号落在 run_train.sh 两次尝试之间的 30 秒里；
    - 落在 worker 装好信号处理之前（train.py:193 之前，即导入 torch/lm05b 和 init_process_group 期间，默认动作直接杀进程）；
    - 或者停下前的那次存盘本身失败。
  - 这时 run_train.sh 会照常重试（臂 MAX_RETRIES=1，退火默认 2），重试的那次一路训到结束，没有任何闸门。
  - 接力最后还会按"因磁盘停下"返回 2。
- **实测**：真实的 v3.1 run_train.sh、torch 2.8 的 torchrun 和 train.py，2 个 gloo rank：
  - worker 一出现就发一次 relay_lib stop-training；
  - 第 0 次尝试 "[run] exit status 1"，没有状态文件；
  - 第 1 次尝试一路跑到 "[run] exit status 0 (finished)"，中间没有任何信号。
- **后果**：
  - 不丢数据：存盘是 .tmp 再改名，保留规则只在存盘成功后才删旧检查点。
  - 但会出现 ENOSPC 崩溃，退火最多白烧约 2×500 步（4 小时以上），wandb 离线文件可能被截断，最后要人来处理。
  - 概率低：每次启动前已要求剩余不少于 15 GiB。但"盘在变满"和"存盘失败"是同一个原因引起的，两者是相关的。
- **建议的改法**：
  - (a) 只在 .tmp 是新的时候跳过，例如 `find "$rd/ckpt" -maxdepth 1 -name 'step_*.tmp' -mmin -3 | grep -q .`。存盘是连续写入，3 分钟没有更新就当作残留，照常检查。
  - (b) 闸门保持有效：DISK_STOP 设上之后，每次连续两次读数都低于阈值，只要 `lib procs --kind workers` 非空，就再发一次 SIGTERM。train.py 收到 SIGTERM 只是置一个标志，重复发没有副作用。新出现的 worker 活过约 60 秒（信号处理已装好）后也发一次。stop-training 的输出要记进状态文件。
  - (c) 模拟器补一个"运行中途按间隔存盘"的用例。现在的 fake_train.py 把所有检查点都放到结束时才写，所以"写检查点时跳过"这个分支在模拟里从来没有走到过。
  - 可选：阈值提到 8。依据是磁盘账：两次存盘之间剩余约 12.1 GiB，接力在存盘期间不采样，而且要连续两次低于阈值才动作，所以 8 在正常运行中也不会触发。好处是停下时那次存盘后至少剩约 3.8 GiB，而不是 1.8 GiB。平均前的检查（第 361 行）在约 12 GiB 时同样能过。

### 次要

| 编号 | 文件:行 | 情形 | 建议 |
|---|---|---|---|
| M1 | relay_after_stage1_v2.sh:18、126 | 接力继承启动它的 shell 的环境。CUDA_VISIBLE_DEVICES 若被设过，会在阶段 1 之后第 239 行停下（声音大，但 GPU 一直空到下次检查）；MAX_RETRIES 会改变退火的重试次数（第 126 行只给臂显式设）；OMP_NUM_THREADS、LOG_DIR、PYTORCH_CUDA_ALLOC_CONF 会与阶段 1 不同 | 第 22 行之后加 `unset CUDA_VISIBLE_DEVICES MAX_RETRIES LOG_DIR OMP_NUM_THREADS PYTORCH_CUDA_ALLOC_CONF`；把 `env \| sort` 记一次进状态文件 |
| M2 | :167-172、206-207 | 锁的 fd 8 和 9 被后台子进程继承。接力被杀之后，选择缓存任务（最长 240 分钟）或还在跑的臂仍持有 relay.lock，重启时提示 "another relay v2 holds relay.lock"，容易误判 | 选择任务的子 shell 加 `9>&- 8>&-`；拿锁失败时，扫描 /proc/*/fd 列出持锁的进程 |
| M3 | :130-137、161、339-341 | R9 监视器因为"z_loss 以外的配置变化"停掉臂 A 时，A 记为 failed，规则 0 用 A 起退火；退火带着同样的变化，又被停一次，白白启动两回。之后重启时，第 339 行接受"本接力、同配比、没跑完"的退火，会续训一个用错误配置训过至少一步的检查点 | log-verdict 为 bad 就直接 fail，这是系统性问题；status 里 runs.anneal.config_check 以 "bad:" 开头时不许续训 |
| M4 | :300-330 | 每次重启都重新打分、重新决定。GPU 上的 bf16 打分不保证逐位可复现，结果在 0.002 附近时可能翻转，第 339-340 行随即停下（"not started by this relay with mix X"）。安全，但要人来处理 | 已记录过决定、而且退火已经开始时，沿用原来的决定，不重新打分 |
| M5 | :88-90、257；relay.env | 启动后改 REP_TARGET_PASSES，部署后的预检 `rep-subset --check-only` 会得出不同的子集，报 "exists with other content"，接力停在部署之后 | 在 relay.env 注明这一项在启动时冻结 |
| M6 | :81、107 | 预检的 CPU 测试用 OMP_NUM_THREADS=4，11:15 第 6 条登记的是 3。启动时的配置演练会导入 fla，可能在阶段 1 训练期间在 GPU 0 上建一个约 0.5 GB 的上下文。无害（有约 12 GB 余量），但没必要 | 改成 3；配置演练加 `CUDA_VISIBLE_DEVICES=` |
| M7 | :350-363 | 退火最后约 1,500 步里若有一次因磁盘停下，avg_last4 会混进一个不在 500 步网格上的检查点，变成 28000/S/28500/28612，而不是登记的 27500/28000/28500/28612 | 真发生时，在报告里写明；或续训后用 `--ckpts` 指定登记的那几个步数 |
| M8 | r12/README.md:28 | 8 卡通用的快速上手命令仍是 `AUTO_SHUTDOWN=1 … main_hybrid.yaml`（没有衰减补丁），复制粘贴仍有风险。CHANGES 已注明没改 | 一并改成 AUTO_SHUTDOWN=0 加 acap 配置，或加一行警告 |
| M9 | :307-308 | 打分不带 --require-cache。后台建选择缓存失败时，每臂打分会在 45 分钟限时内自己重建"只有完全副本"的选择。实测完全副本部分只需几分钟，能完成，但失败被悄悄吞掉了 | 第 301 行 rc≠0 时记 flag；打分时加 --require-cache，让失败显式化 |

## 二、逐条核对决定（16:00 的 R1–R12、P4、P5、D1–D3；19:50 三点；20:10 登记）

| 条目 | 实现 | 核对结果 |
|---|---|---|
| R1 AUTO_SHUTDOWN | 第 22、59、176 行 export；第 126 行每次启动 env 显式给 AUTO_SHUTDOWN=0；ARM_IDLE_SHUTDOWN 存在就拒绝启动（第 180 行） | 对。只有 run_train.sh:43 和 watchdog.py:199-204 两个会关机：前者被覆盖，后者在实例上没在跑。模拟 normal 中从 AUTO_SHUTDOWN=1 的 shell 启动，每次启动都是 0，shutdown 桩没被调用 |
| R2 锚定匹配 | relay_lib:59-66、231-247；等 PID 加起始时间，僵尸算退出 | 对。用实例真实的 nvidia-smi 两行输出（`<pid>, 65822` ×2；`0, 65831`/`1, 65831`）喂 gpu_state，判为 busy；空闲时为 free。真实 worker 命令行 `…/python -u -m lm05b.train` 匹配，两个都收到信号（实测）。PID 1 是 bash 且没有僵尸，所以多半走"活 launcher"这一支，有单元测试 |
| R3 一臂失败 | 第 284-296 行；规则 0 | 与 16:00 一致 |
| R4 预检前移 | 第 68-118、202、257 行 | 对。在实例上会真跑 11 个 CPU 测试（容器 2 核约 160 秒）和 33 个单元测试；那个需要 /root/autodl-tmp/lm05b 的用例，我用阶段 1 正在跑的代码副本跑过，通过 |
| R5 重跑保护 | 第 268-278、333-344 行；relay_lib:653-686 | 臂对。退火见 M3 |
| R6 去副本接口 | eval_dedup_en.py:494-497；接力第 299-317 行 | 对 |
| R7 非有限值 | ab_decide_v2.py:54-73、159-168 | 对 |
| R8 环境 | 第 175-178 行 | 对。lm05b_env.sh 会覆盖 PYTHONPATH（env_setup.sh 生成的版本），所以 transformers 4.49 的覆盖目录进不来，前提是实例上的这个文件没被改过（见第五节清单）。其他继承的变量见 M1 |
| R9 数值比较 | relay_lib:178-212、452-468、544-568 | 对。监视器的后续处理见 M3 |
| R10 冻结时点 | 第 232-234 行 | 对。REP_TARGET_PASSES 例外，见 M5 |
| R11 间隔 | a800x2_anneal_ab_v2.yaml:28-31 | 对。eval 条件 `step == total_steps` 在 train.py:388，存盘在 :424 |
| R12 残留 | r12/、第 249-251 行 | 两处已改；README:28 见 M8 |
| P4 两阶段部署 | deploy_v31_gated.py:68-110 | 对。哈希表与 deploy_v31.sh 一致（有单元测试） |
| P5 | code_tests/test_v31_p5.py | 3 个用例都真实；在 real_pytest 模拟里两次预检都跑了 |
| D1 只能 A 或 B | ab_decide_v2.py:123-128、207；relay_lib:323-334；接力第 328-329 行 | 三处把关都在。min(M5) 只在 A、B 之间取 |
| D2 A_rep | relay_lib:344-427；配置；数据闸门 4.194e8，子集 1.3–2.0 遍 | 对。TokenSource 读 meta 文件路径，阶段 1 正在跑的 loader 也支持 |
| D3 | 报告所有差值，近线 0.001 | 对。阈值 0.002/0.003/0.010 与设计说明相同；除描述性的"评测抽样标准误"外没有噪声估计，与 16:00 一致（不加换种子臂） |
| 19:50 第 1 点 磁盘账 | 设计说明第十一节 | 已改为自下而上的逐项账；"0.5–1 GB"那句已删并注明作废 |
| 19:50 第 2 点 磁盘闸门 | 第 138-160、288-290、353、360-362 行 | 基本做到：先存盘再停，状态 3 不重试（实测），绝不删数据，可续训。盲区见 I2 |
| 19:50 第 3 点 32 篇只作描述 | ab_decide_v2.py:140-148 | 对：规则里没有任何地方读 out['descriptive']，有单元测试 |
| 20:10 第 3 条 降幅低于 1% 告诉用户 | —— | 没接上，见 I1 |

CHANGES.md 的行号我抽查了约 60 处，都在 ±1 行以内。唯一的偏差：anneal_ab_Arep.yaml 写的"第 11 行"实为第 12 行。

## 三、决策规则（第 3 点）

- 只能 A 或 B：
  - `_decide` 里所有 choice 赋值都只有 'A'、'B'、None，外层再加断言。
  - 300 组随机输入的测试，我复跑通过。
  - lib data-of 对 A_rep 抛断言，接力第 328 行再拦一次。
- 退路：
  - A 没跑完：规则 0，用 A。
  - A 跑完但非法（NaN、inf、负值、缺终点评测）：停下等人。
  - A_rep 无效：规则 1，用 A。
  - B 无效：规则 3，用 A 并标记。
  - 去副本缺失、文件读不出、文档集合不同：所有臂一律退回 val/en_web/bpb，并标记。
  - 打分超时：杀掉，按缺失处理。
  - 以上都与设计说明第五、八节一致。
- 浮点细节：差值恰好等于 0.002 时，可能因浮点误差判为不通过。但这种情况一定落在近线标记（±0.001）里，不另作处理。

## 四、空间闸门（第 4 点）

- **SIGTERM 之后先存盘再停**（实测，真实的 v3.1 run_train.sh、torch 2.8 的 torchrun、train.py，2 个 gloo rank，只在测试里用 sitecustomize 把 NCCL 换成 gloo）：
  - relay_lib stop-training 匹配到 2 个 worker；
  - 两个都打印 "received signal 15: will checkpoint and exit after this step"；
  - 存下 step_00000013，带 DONE、model.pt、optim.pt；
  - 日志 "[run] exit status 3 (stopped)"，只有 1 次尝试，退出码 3，不重试。
  - 机制是：train.py:419-423 把停止标志在两个 rank 间 all_reduce，所以两个 rank 一致地在同一步存盘（:424-429），然后写 stopped（:434）。
- **状态 3 不被重试**：run_train.sh:36 对 0、3、4 都直接 break。
- **写检查点时跳过检查**：会漏，见 I2 盲区 1。
- **续训从哪个检查点开始**：train.py:219-225 取最新的、带 optim.pt 的检查点；stage_start 和 loader 游标都取自它的 meta。由于 ckpt_keep_optim=1，最新的就是因磁盘停下时存的那个，续训起点正确。
- **阈值 6 GiB**：
  - 按磁盘账，退火在两次存盘之间约剩 12.1 GiB，存盘瞬间约 7.9 GiB。接力不在存盘期间采样，所以 6 在正常运行中不会触发。
  - 触发时那次存盘（4,288 MiB ≈ 4.19 GiB）之后至少剩约 1.8 GiB；退火的保留规则随后会再腾出约 4.2 GiB。
  - 结论：合理但偏紧，可选提到 8（见 I2）。磁盘账本身不含导出、lm-eval 缓存和 inductor 缓存。

## 五、实例与容器的差别（第 5 点）和启动前清单

已核对、不会出问题的：
- **nvidia-smi**：按实例真实输出格式测过，进程表非空时判为 busy。阶段 1 结束后，进程表空、显存低于 2048 MiB 才算空闲。
- **PID 1 是 bash**：它会回收孤儿进程（实例上 0 个僵尸），所以走"活 launcher"一支；万一出现僵尸，也算作已退出。
- **CPU 线程**：nproc 8。训练沿用 run_train.sh 默认的 8（M1 除外）。选择缓存是单线程 numpy。预检 CPU 测试的线程数见 M6。
- **两套 venv**：接力只用 envs/lm05b。eval_dedup_en.py 只需要 numpy、torch、tokenizers 和训练 venv 里本来就有的 transformers（token_byte_lengths 用它），不需要往训练 venv 装任何东西。接力的任何文件都不引用 envs/lm05b_eval 或 4.49 的覆盖目录。
- **HF_HUB_DISABLE_XET**：接力不下载任何东西，分词器从本地读，与此无关。
- **Python 版本**：6 个 Python 文件按 3.8 语法解析都通过。接力在 source lm05b_env.sh 之前用系统 python3，只调用标准库的子命令。
- **numpy 1.x/2.x**：uint64 运算都用 np.uint64 标量，两个版本行为一致。

启动前，主智能体在实例上只读核对：
1. `python3 relay_v2/relay_lib.py procs --kind launcher` 恰好输出 1 行，是阶段 1 的 launcher。找不到时，接力会直接做结束判断，并在启动时就停下（安全，但等于没启动）。
2. `cat /root/autodl-tmp/lm05b_env.sh`：只激活 envs/lm05b，PYTHONPATH 只有代码目录，没有 4.49 覆盖目录。
3. `ls /root/autodl-tmp/runs/`：没有 a800x2_ab_A、a800x2_ab_B、a800x2_ab_A_rep、a800x2_anneal。外来的退火目录要到 04:15 才会被发现，届时 GPU 会空等。另外 fineweb_edu_score4/meta_rep_sub.json 应当不存在。
4. 启动用的 shell 里 `env | grep -E 'CUDA_VISIBLE_DEVICES|MAX_RETRIES|OMP_NUM_THREADS|LOG_DIR|AUTO_SHUTDOWN'` 应为空（或在 M1 修好之前用 `env -u … setsid nohup bash …` 启动）。
5. wandb 打包循环仍在运行，用户要在 wandb 上看退火。
6. 启动后看 relay_status.json：
   - phase 为 waiting，launcher.found_at_start 为 true，pid 正确；
   - pre_start_pytest.log 为 "11 passed"，pre_start_relaytests.log 为 "33 passed"。
7. 阶段 1 结束前后不要占用 GPU。部署、每臂、打分前各最多只等 30 分钟。

## 六、两个脚本（第 7 点）

**eval_dedup_en.py**

- **成员选择**：
  - 范围：fineweb_edu 的 val，评测范围是前 1024 个 4096 窗口，文档至少 32 token，起点 < 1024·4096+1。与 val_windows 和 did201 的范围一致。
  - 副本：9 个源 train 部分里的完全副本，用 blake2b-8 加（长度、前两个 token）预筛，与 check_1010_did201.py 相同。我的合成数据里放了 50 篇 val 文档的副本：其中 ≥32 token 的 46 篇全部找到，另 4 篇不足 32 token，按规则不计。
  - 13-gram 只作敏感性报告。
- **字节**：
  - E 用的是 token 字节表，特殊 token 不计，与 evaluate_bpb 一致。
  - clean32 的文档是 did201.json 的 sel_clean[:32]（索引指向第一个 val 分片里 ≥32 token 的文档），字节是 `decode(toks[1:])` 的 UTF-8 长度，截断到 1025 个 token。与 check_1415_ddconv.py 逐行一致。
  - did201.json 由 check_1010_did201.py 写出，里面有 'maxlen'，所以不会因为缺这个键而不报告。
- **GPU 上的 bf16 打分没测过**：
  - 路径与训练评测相同：按分隔符重置（build_doc_context 和 cu_seqlens），bf16 autocast（FA2 要求），只是没有 compile。
  - 风险只有两种：一是崩溃，会退回 en_web，已登记；二是一个对所有臂都一样的偏差，在 E(A_rep)−E(A) 里抵消。不要在阶段 1 训练时上 GPU 去试：显存余量只有约 12 GB，有挤爆训练的风险。
- **选择缓存在真实数据上的耗时和内存**（实测加外推）：
  - 合成数据，9 源共 4.5 亿 token：墙钟 25.4 秒，峰值 RSS 1,186 MiB。
  - 单源 2 个 2.5 亿 token 分片（prepare.py 默认的分片大小）：31.4 秒，峰值 RSS 1,566 MiB。
  - 折算约 62 纳秒/token（容器单核，数据都在页缓存里）。20.5B token 约 21 分钟纯 CPU；在实例上 nice 19、空闲 I/O，退火源约 9 GB 可能要冷读，估计 20–45 分钟。
  - 峰值 RSS 约 1.6 GiB（最大分片的布尔数组约 250 MB，加上 1678 万 token 一块的哈希临时数组），另有不超过约 41 GB 可回收的页缓存，其中阶段 1 的 32 GB 多半已经在缓存里。
  - 实例 cgroup 上限 240 GiB，当前用 94 GiB，其中 RSS 5.9 GiB。加上它之后 RSS 约 7.5 GiB，不会触发 OOM，不威胁训练。
  - 它不会拖住接力：接力只在第 4 步（约 04:00）才等它，SELECT_TIMEOUT 为 240 分钟。

**overlap_score4_1820.py**

- 口径正确：
  - 切片中 ≥32 token 的文档，在阶段 1 fineweb_edu train 里有完全副本的文档占比和 token 占比；
  - 按分片的占比；
  - 反向占比，以及切片内部的重复；
  - 完整落在 A_rep 前缀内的文档的占比。
- 与 eval_dedup_en.py 用同一种哈希和预筛。prepare.py 不会把一篇文档拆到两个分片，所以分片末尾的处理是对的。
- 只算完全副本，所以是"已经读过"的下限，近似重复不计，报告里要写明。
- 纯 CPU，读约 7.3B token，独立于接力。

## 七、测试是否测到了它声称的东西（第 6 点）

- 接力模拟里 python、torchrun、pytest、eval_dedup_en、avg_ckpt、nvidia-smi 都是桩。fake_train.py 把检查点都放到结束时才写，SIGTERM 时只存 start+1。所以：
  - (1) "写检查点时跳过"和"存盘瞬间的低点"两个分支从来没走到，见 I2(c)；
  - (2) 真实的 SIGTERM 路径只是模拟出来的，我已用真实组件补测，通过；
  - (3) 只有 real_pytest 一个用例跑了真实测试，其余用例里预检的测试是空转通过的，这是有意的设计，不算问题。
- avg_ckpt 在模拟里是桩。我核对了真实 CLI：`--run`、`--last`、`--out` 与接力第 363 行一致。
- test_r12_files_* 的 YAML 等价检查只在设了 LM05B_V31_TREE 时才做，在实例上会悄悄跳过。不过 apply_r12.py 替换前自己会做同样的检查，所以没有缺口。
- 单元测试 test_rep_subset_loads_with_the_real_token_source 在实例上会导入正在跑的代码。它用了 PYTHONDONTWRITEBYTECODE=1，不会往代码目录写 __pycache__，没问题。
- 其余用例（决定规则、模糊测试、僵尸、nvidia-smi 桩、run-state、部署）都是真的在测。

## 八、C1/C2

不影响启动：接力和两个脚本都不调用 check_1415_ddconv.py。按 16:00 的要求，C1/C2 要在正式与参照模型比较之前做完，也就是退火之后。

## 九、我复跑的测试和用例

1. 接力单元测试（副本；LM05B_CODE 指向阶段 1 正在跑的代码 lm05b_acap，LM05B_V31_TREE 指向 lm05b_v31）：33 passed，实例才有的那个用例也跑了。
2. 接力模拟（把模拟器复制到 /tmp/rt_relay_v2/sim2，只改了它自己的路径；用例里的交付文件逐字节相同），共 7 项检查全部 PASS：
   - normal，含重跑：93 秒；
   - disk_anneal，2 项：108 秒；
   - config_watch：128 秒；
   - real_pytest：代码测试启动和部署后各 11 passed，用时 160.6 秒和 156.6 秒；接力测试各 33 passed；
   - launcher_gone：62 秒。
3. 真实 SIGTERM 路径（我新写的测试，见第四节）：通过。
4. 过早的单次 SIGTERM（见 I2）：第 0 次尝试 exit 1，第 1 次尝试跑完 exit 0。复现了盲区 2。
5. eval_dedup_en.py --select-only 的两组合成数据计时和内存（见第六节）。
6. 用实例真实的 nvidia-smi 行测 gpu_state：判断正确。
7. SHA256SUMS 的 21 个文件全部一致；6 个 Python 文件按 3.8 语法解析通过。

没做：
- GPU 路径；
- 全部 26 个模拟用例（交付方已跑过，我挑了关键的 5 个）；
- 部署测试和去副本的合成数据测试（交付方已跑，我只读了代码）。

## 十、改进建议与对目标的再审视

- I1 和 I2 两条，加上 M1、M2、M3 的修法，合计约 30 行。改完以后需要做的复核：
  - 复跑单元测试；
  - 复跑模拟的 normal、disk_anneal、disk_arm、config_watch，以及新加的"中途存盘"用例；
  - 重算 SHA256SUMS；
  - 只把差异部分给红队看，不必整套重审。
- 对目标：接力本身不改变主风险。20:10 已写明，按 32 篇的英文拟合，退火要涨约 2.4%，bits/byte 才能与 DataDecide-300M 持平。A 臂 400 步的降幅是第一个实测数据点（只是下限），所以 I1 不是形式问题。
- 建议现在就和用户约好：降幅低于 1.0% 时有哪几种做法（例如按口径 (c) 只主张"接近持平"，并提前定好数值线；或者把英文结论改以去副本子集为主），免得到时临时决定。
