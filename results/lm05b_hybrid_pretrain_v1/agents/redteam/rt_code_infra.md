# 红队报告 rt_code_infra：lm05b 的代码与工程可靠性

- 审查时间：2026-12-26 晚。审查对象：代码工作副本 `/home/claude/lm05b/`，以及 `/home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/` 下截至 12-26 18:10 的记录。
- 方式：只读审查代码、配置、日志和表格，没有接触实例，没有运行训练、评测或模型代码。文中的行号都指工作副本；`agents/`、`tables/`、`logs/` 指结果包里的文件。
- 哈希核对：以下 6 个文件在工作副本里的 sha256 前 16 位与 decisions.md 的记录一致：`stage1_mix_en55.yaml`、`a800x2_stage1.yaml`、`a800x2_anneal.yaml`、`stage1_mix.yaml`、`lm_eval_wrapper.py`、`test_eval_text.py`。`train.py`、`loader.py` 等核心代码没有记录过哈希，实例上的版本是否一致待核实（待核实第 1 条）。

## 发现（按严重度排序）

### 1. 阶段 1 结束后没有任何程序接着启动退火；如果照配置注释启动退火，训练一结束机器就关机，平均、导出、评测都还没做

- 严重度：中。GPU 会空转数小时；如果浏览器桥长时间断开，可能超过一天。S5 的结果也会推迟。
- 可能性：高
- 证据：
  - `scripts/launch_stage1.sh:20–25`：`run_train.sh` 返回 0 之后，脚本只给最后一个检查点打 KEEP 就退出。`agents/pipeline.sh:5` 写明 G1 以后的步骤都在检查时决定。`agents/*.sh` 里没有任何接力脚本。
  - `tables/timeline_estimate.csv`：时间表假定退火在 12-29 22:46 开始，也就是阶段 1 于 22:36 结束后 10 分钟。
  - 每次检查都要经过用户 Mac 上的浏览器桥，而 12-25 22:35 那次检查三次都没连上（`agents/decisions.md:80`）。实际检查间隔为 3.3–8 小时（`decisions.md:96–111`）。
  - `configs/train/a800x2_anneal.yaml:4` 给出的启动命令是 `NGPU=2 AUTO_SHUTDOWN=1 bash scripts/run_train.sh …`。`scripts/run_train.sh:30–33` 在训练循环以状态 0 结束后，立刻打包 wandb 并执行 `shutdown`。这与 `agents/AGENTS.md:26` 不符：章程规定 S5 依次做“退火、检查点平均、导出 Qwen3.5、下游评测”，全部完成后才关机。
- 机制：
  - 阶段 1 约在 12-29 22:36（夜里）结束。从这时起到下一次能连上的检查之前，两张 A800 空转并照常计费。
  - 如果照注释启动退火，存完第 28612 步的检查点后机器立即关机，`avg_ckpt`、`export_hf`、`eval_model.sh` 都不会运行。
  - 按用户记忆里的偏好，定时检查一旦发现机器已关机就停止，不再续排。所以不会有人自动补做这三步。
  - 推测（待核实第 9 条）：AutoDL 关机后不保留 GPU，再开机可能要等卡，或只能用无卡模式开机。若是这样，最终评测还会推迟。关机期间只按数据盘计费（[参考](https://yangmao.ai/zh/compute/autodl/)）。
- 如何验证：待核实第 2、3 条，内容是进程树、`AUTO_SHUTDOWN` 环境变量、`ARM_IDLE_SHUTDOWN` 文件和 crontab。注意：如果 `ARM_IDLE_SHUTDOWN` 存在，阶段 1 结束 30 分钟后 watchdog 就会关机（`lm05b/agents/watchdog.py:199–205`）。
- 建议：
  - 写一个 S5 接力脚本，用 `setsid nohup` 启动。步骤如下：
    1. 等 `step_00022889/KEEP` 出现；
    2. 运行 `check_data --data configs/data/anneal_mix.yaml --tokens 6e9`；
    3. 跑 20 步退火短测，注意第 4 条提到的短测工具缺陷；
    4. 以 `AUTO_SHUTDOWN=0` 运行退火的 `run_train.sh`；
    5. 依次运行 `avg_ckpt`、`export_hf --verify`、`eval_model.sh`，然后打包；
    6. 以上全部成功后才关机。
  - 这是章程“三个自动动作”（AGENTS.md:3）以外的新自动动作，什么时候关机又牵涉预算，所以**需要用户批准**。
  - 退火配比也要在阶段 1 结束前定下来，例如要不要跟阶段 1 一样提高英文比例。

### 2. torchrun 把 worker 的退出码 3 报成失败（退出码 1），所有以“3 = 手动停机”为前提的判断都不成立；部署脚本时还要防止原地改写正在运行的 bash 脚本

- 严重度：中
- 可能性：高（12-26 06:31 已经遇到过一次）
- 证据：
  - `lm05b/train.py:35–37, 226`：收到信号后存检查点，然后 `return 3`。
  - `scripts/run_train.sh`：第 5–7 行的注释说明退出码 3 表示被信号停止；第 25 行只在状态为 0 或 3 时不重试；第 31 行只在状态不等于 3 时才允许关机。
  - `decisions.md:102`：torchrun 把退出码 3 报成 ChildFailedError；外壳如果还在，就会用旧配比重试。
  - `scripts/ablations.sh:81` 里的 `rc -eq 3` 同样永远不会成立。
  - PyTorch elastic 自己接管 SIGTERM、SIGINT、SIGHUP、SIGQUIT；关闭 worker 时先发信号，默认等 30 秒后改发 SIGKILL（[源码](https://docs.pytorch.org/docs/2.1/_modules/torch/distributed/elastic/multiprocessing/api.html)）。
- 机制：
  - 在外壳看来，手动停机就是崩溃，它会按启动时的参数重试最多 2 次。06:31 如果没有先杀掉外壳，训练就会用旧配比续上。
  - 带 `AUTO_SHUTDOWN=1` 时，“手动停机不关机”这条保护永远不会生效：手动停的退火会被重试，重试用完后照样关机。
  - 以后任何一个会话照 `run_train.sh` 的注释操作，都会踩到这个坑。
- 部署风险：bash 是边读脚本边执行的。
  - `launch_stage1.sh` 现在停在第 20 行，阶段 1 结束后才会读第 21–25 行（打 KEEP）。
  - `run_train.sh` 现在还在第 19–29 行的循环里，循环结束后才读第 30–35 行（打包、关机判断）。
  - 如果用 `cp` 或编辑器原地覆盖这两个文件，正在运行的 bash 会从旧的字节位置去读新文件，可能跳过 KEEP、重复某些行或执行半行命令。最坏的情况是正好从第 33 行的 `shutdown` 开始执行（推测）。
- 如何验证：
  - 在实例上只用 CPU 跑一行命令，约 1 秒：`python -m torch.distributed.run --standalone --nproc_per_node=1 --no-python /bin/sh -c 'exit 3'; echo rc=$?`，预期输出 `rc=1`。
  - 或者在旧日志里找：`grep -n -E 'ChildFailedError|exitcode' /root/autodl-tmp/logs/train_20261226_002235_75252.log | tail`。
- 建议：
  - `train.py` 因信号停机时，在 run_dir 写一个 `STOPPED_BY_SIGNAL` 文件（内容为步数）。`run_train.sh` 和 `ablations.sh` 根据这个文件、而不是退出码，判断是否为手动停机；手动停机时不重试、不关机。
  - 修好之前，手动停机继续按“先杀外壳，再给 worker 发 SIGTERM”的顺序做。
  - 部署任何 `.sh` 文件都先写成新文件再 `mv` 过去（换成新 inode，正在运行的 bash 仍读旧文件），不要用 `cp` 覆盖。
  - 这些都是改代码，不涉及目标和预算。

### 3. 加载器续训时不重复、不跳过数据，条件比记录里写的窄：每个源的打乱顺序由它在列表里的位置和启动时的窗口总数决定

- 严重度：中
- 可能性：中。用户正在问要不要继续调整配比，而再提高英文比例最自然的做法恰好会触发这个问题。
- 证据：
  - `lm05b/data/loader.py:117`：`src.perm(self.seed, si, st["epoch"])`，打乱的随机种子用的是源在列表里的位置 `si`，不是源的名字。
  - `loader.py:57–62`：排列的长度是 `n_windows`；`loader.py:26–41`：`n_windows` 来自启动时读到的 meta.json；`loader.py:93–99`：读取位置（游标）按源的名字恢复。
  - `configs/data/stage1_mix_en55.yaml:6–10` 指向的是会继续写入的数据目录（读其中的 meta.json），不是冻结的 meta 文件。`scripts/prepare_data.sh:7–8` 写明调高目标后会接着往同一个源目录追加数据；`lm05b/data/fetch.py:362–382` 每处理一批就重写一次 meta.json。
  - 英文已读到 2.05 遍（`decisions.md:102`），离 2.5 遍的数据闸门不远。`AGENTS.md:34` 把“加 token 时扩充数据”写成了标准做法。
  - `lm05b/tools/check_data.py:31–39` 按“新配比 × 整段预算”估算遍数，不管已经读了多少，也发现不了打乱顺序被换掉。
- 机制：
  - 重启时只要出现两种情况之一，当前这一遍的排列就会换成另一个随机顺序，而游标还停在原来的位置：
    - (a) 源的顺序变了，例如插入、删除或调换了源；
    - (b) 某个源追加了数据分片。
  - 以第 4900 步左右的英文为例：本遍已读约 41%（0.659B + 3403 步 × 0.55 × 1,048,576 ≈ 2.62B，占 6.331B）。
    - 如果追加 30% 的英文数据后重启：本遍剩下的窗口中，约 0.28N 本遍已经读过（约 1.8B token）；另有约 0.19N 还没读过的旧窗口被推到下一遍。
    - 如果只调换源的顺序（N 不变）：也会有约 0.24N 重复读。
  - 这种情况下训练不会报错，loss 曲线上也看不出来。
  - 06:31 那次切换保持了源名和顺序，所以只要五个源的 meta.json 在 00:22 之后没有改过，就没有问题（待核实第 4 条）。
  - 退火配比里 wiki 能接着阶段 1 的位置读，只是因为它在两份配置里碰巧都排第 5 个；一旦调整 `anneal_mix.yaml` 里源的顺序，这一点就不成立了。
- 如何验证：
  - 实例上：按待核实第 4 条，确认五个 meta.json 的修改时间都早于 12-26 00:22。
  - 本地 CPU 小测试：用 `tests/conftest.py` 的合成语料建一个两源的 `MixtureLoader`，走若干步后存下状态；调换源的顺序，或给一个源追加分片，再 `load_state_dict`；统计本遍内重复出现的窗口数。
- 建议：
  - 本阶段内再调配比时：源名和顺序都不变；新数据作为新名字的源加在列表末尾，不往现有源的目录里追加。可以把五个源的 meta.json 各复制一份为 `meta_stage1.json`，并让配置指向它，窗口数不变，打乱顺序也就不变。
  - 代码上：
    - 在加载器状态里记下每个源的 `n_windows` 和排列编号，恢复时如果不一致就报错（旧检查点没有这两个字段时跳过检查）；
    - `check_data` 增加从检查点读取游标、按实际已读量计算遍数的选项。
  - 这两项只改代码，不改目标或预算，只能在下一次计划内的重启时部署，不能为此单独停机。补英文数据属于增加数据预算，**需要用户批准**。
  - 另外，验证 BPB 用的是固定的窗口，调配比不影响它；判断配比效果要看各领域的验证 BPB，不要看训练 loss。

### 4. 关键路径基本没有端到端测试；所谓“短测检查能否续训”，实际只检查了 optim.pt 是否存在

- 严重度：中
- 可能性：中
- 证据：
  - `agents/reports/2026-12-25_1805.md:7` 和 `decisions.md:47` 都说短测会检查能否续训。但 `lm05b/tools/check_smoke.py:51–56` 只检查最后一个检查点有 DONE 和 optim.pt；`scripts/smoke_test.sh:15–18` 只跑一次 `run_train.sh`（`MAX_RETRIES=0`），中间不停机、不续训。
  - `tests/test_train_e2e.py:35–52` 只在 CPU 单进程、玩具规模上测了“阶段 1 → 分叉退火”。没有以下测试：中途停机续训后与不停机的结果逐位比较、改配比后续训、调换源的顺序。
  - `avg_ckpt.py` 和 `run_train.sh`/`launch_stage1.sh` 的退出码、重试、关机分支都没有测试。
  - 导出的 HF logit 对拍只用了 tiny 配置（`tests/test_model.py:81–101`：rope_fraction 0.5，mrope_section [4,2,2]）；主配置是 256 维里旋转 64 维、[11,11,10]（`lm05b/tools/export_hf.py:20–24, 48–50`）。
  - `check_smoke.py:41, 52` 按从第 0 步开始的步数去找评测记录和 `step_00000060` 检查点。退火是从第 22889 步分叉的，直接拿 `smoke_test.sh` 测退火配置会误报失败。
  - 两卡第一次真正续训发生在第 1497 步，而且与换配比同时，只能间接判断续训是否正确：第 1490、1498、1510 步的梯度范数分别为 0.075、0.093、0.067，loss 没有因续训而跳变（`tables/stage1_train_curve.csv`）。
- 机制：退火分叉（init_from、新数据源、1-sqrt 衰减、每 500 步存档、只有最新 1 个检查点保留优化器状态）、检查点平均、主配置导出、外壳脚本，这些都将第一次在正式运行里执行。一旦出错，要么白跑一天退火，要么导出的模型与训练出来的不一致。
- 如何验证/建议：
  - 补四个只用 CPU 的测试：
    - (1) 用 `train.main` 一口气跑 40 步，与“跑 20 步 → 按信号停机 → 续训 20 步”比较，参数应逐位相等（用 `decay_steps: 0`，学习率与总步数无关）；
    - (2) 改权重续训后，每个源本遍内没有重复窗口；调换源的顺序时这个测试应当失败（对应第 3 条）；
    - (3) 对三个 tiny 检查点运行 `avg_ckpt`，结果能被 `bpb_text` 读取；
    - (4) 用主配置的形状、随机小权重在 CPU 上做 `export_hf` 对拍。
  - 让 `check_smoke` 按 `stage_start + k·every` 计算步数。
  - 阶段 1 结束、正式退火开始前，以 `step_00022889` 作为 `init_from`（只读），在临时 run_dir 里跑 20 步退火，检查三点：学习率比例从约 0.987 开始；新数据源的游标从 0 开始；wiki 的游标接上阶段 1。
  - 最后这一步约需 10 分钟 GPU，时间表里要留出来。

### 5. 无人值守时训练可能悄悄停下：watchdog 不会因为“训练进程没了、重试用完、loss 尖峰”报警，而能续训的检查点只覆盖最近 1000–2000 步

- 严重度：中
- 可能性：低–中
- 证据：
  - `lm05b/agents/watchdog.py:140–148`：“没有新指标”和“GPU 全部空闲”两条告警，都要求 lm05b.train 进程还在。进程消失后只有 idle_min 在增加，不会告警。
  - watchdog 没有 loss 尖峰规则（回退规则只写在 `decisions.md:95`），告警也只写进 status.json，不推送给任何人。
  - `watchdog.py:99, 117` 调用 `os.path.getmtime` 时没有异常保护，主循环（`:182–207`）也没有 try。短测结束时会删掉自己的 run_dir，这时 watchdog 有很小的概率自己崩溃。
  - `run_train.sh:12, 26–28`：最多重试 2 次，每次间隔 30 秒。
  - 数据顺序完全由步数决定（`loader.py:104–106`）。如果某个批次会触发崩溃，三次尝试都会在同一步崩溃，每次最多白算约 1000 步，约 4.1 小时（检查点间隔为 1000 步，`a800x2_stage1.yaml:34`）。会不会真有这样的批次属于推测。
  - `a800x2_stage1.yaml:35–37`：只有最新 2 个检查点有 optim.pt。检查间隔为 3.3–8 小时，约 800–2000 步，而且出现过整次连不上的情况（`decisions.md:80`）。
  - torchrun 会注册自己的 SIGHUP 处理函数，覆盖 nohup 设置的忽略（[PyTorch 论坛](https://discuss.pytorch.org/t/ddp-error-torch-distributed-elastic-agent-server-api-received-1-death-signal-shutting-down-workers/135720/13)）。`agents/early_compare.sh:8` 用的是 `nohup setsid`，阶段 1 的启动方式没有记录。
- 机制：
  - 最坏情况一：同一步崩溃三次，白算约 12 小时后停住。
  - 最坏情况二：启动训练的 JupyterLab 终端被关掉 → 收到 SIGHUP → torchrun 给 worker 发 SIGTERM，只等 30 秒。一步约 14.7 秒，再加上存 4.2 GB 检查点，可能来不及（推测）。如果外壳没有用 nohup，就不会重试；要到下一次检查才会发现训练停了。
  - 如果 loss 尖峰在被发现前已经持续了 1000–2000 步以上，尖峰之前的检查点已被删掉 optim.pt，只能用 reset_optimizer 回退。
- 如何验证：按待核实第 2 条看会话和 TTY：TTY 为 `?` 且 SID 等于进程自身的 PID，说明用了 setsid；如果显示 `pts/N`，关闭对应终端就会让训练停下。再看 `status_history.jsonl` 最后几行，确认 watchdog 还在更新。
- 建议：
  - watchdog 增加三条告警：没有训练进程而最新指标的步数小于 total_steps；按 `decisions.md:95` 的尖峰规则；同一步崩溃两次。主循环加上 try/except。
  - `run_train.sh` 发现两次崩溃发生在同一步时就停止重试，避免继续白算。
  - 以后所有启动一律用 `setsid nohup`。
  - 可选：把 `ckpt_keep_optim` 改为 3，多占约 2.2 GB，在下一次计划内重启时生效。这属于改配置，**需要用户批准**。

### 6. fla 变长内核只对拍了 q/k/v 的梯度，而且段长都不少于 77 个 token；决定门控参数的 g、β 梯度和短段从没验证过

- 严重度：中。如果有错，GDN 的门控参数会被系统性地训偏，而 loss 曲线看不出来。
- 可能性：低
- 证据：
  - `tests/test_gpu.py:18–44`：只有 q、k、v 设了 requires_grad，g 和 beta 是常量；段长为 77、223、150、150；形状是 4 头、K=V=64。主模型是 16 头、128 维（`configs/model/main_hybrid.yaml:15–18`），这个形状从没对拍过。
  - `A_log`、`dt_bias`、`in_proj_a`、`in_proj_b` 的梯度全部来自 fla 的 dg/dβ（`lm05b/model/gdn.py:284–292`）。
  - 项目已经遇到过随形状出错的 fla 内核：12 个头时 wy_dqkg 非法访存（`gdn.py:59–65`）。
  - fla 修过多个变长或短段相关的 bug，例如 0.6.0 修了短段 causal_conv1d 的梯度和 GDN 门控读取的掩码，0.5.1 修了打包变长的启动（[fla releases](https://github.com/fla-org/flash-linear-attention/releases)）。
  - 评测也会用到 1 个 token 的段：`lm05b/eval/bpb_text.py:165` 和 `lm05b/eval/lm_eval_wrapper.py:108` 用 <|endoftext|> 在右侧补齐，每个补齐位置都会被当成一个新段。
- 机制：G1 里混合结构胜过纯注意力，主模型又领先 Pythia，说明没有大错。剩下的风险是段边界附近的小误差，会让门控和衰减学偏，但不会报错。
- 如何验证：在 `test_fla_kernel_matches_reference_varlen` 里给 g、beta 也加上 requires_grad；加入长度为 1、2、3、63、64、65 的段，再在 T−1 处放一个分隔符；另用主模型形状（16 头、128 维）各跑一次。与 fp32 参考实现对比 dq、dk、dv、dg、dβ。显存不到 1 GB，几秒钟就能跑完，可以等阶段 1 结束后跑，或经同意后在 GPU 1 上跑。
- 建议：先只加测试，不改代码，测试失败了再决定怎么办。不涉及目标和预算。

### 7. 退火用的英文、数学高分切片是阶段 1 数据源的子集，按文档算实际约读 3.9 遍；数据闸门和配置注释都按“不重复”计算

- 严重度：低–中
- 可能性：高（数据流程的写法决定了一定会重叠）
- 证据：
  - `scripts/prepare_data.sh:86–89`：`fineweb_edu_score4` 和 `finemath4` 是用同一次 fetch 的 `--slice` 生成的。`fetch.py:466–482`：切片从同一批下载的文件里筛出 int_score ≥ 4 的文档，只跳过第 0 批的第 0 个文件（验证集就出自这个文件）。
  - `configs/data/anneal_mix.yaml:1–3` 的注释说不会重复读窗口；`check_data.py:31–39` 只按每个源分别计算。
  - 阶段 1 的英文要读 2.05 遍（`tables/stage1_mix_switch.csv`），退火要把英文高分切片读 1.81 遍（`agents/reports/2026-12-26_0630.md:23`）。
- 机制：
  - 与主源共用文件的那部分高分英文文档，阶段 1 平均已见过约 2.05 次，退火再见约 1.81 次，合计约 3.9 次。
  - 数学类似：0.89 + 约 1.9 次。后者按 lean60 的 MATH_HQ 0.5B 估算，待核实。
  - 闸门的 2.5 遍上限按源计算，发现不了这种重复。
  - 退火里的“高质量新数据”，有相当一部分其实是重读。
- 如何验证：按待核实第 5 条，比较两边 meta.json 里的 `inputs`，算出切片文件中有多少与主源重叠；再运行 `python -m lm05b.tools.check_data --data configs/data/anneal_mix.yaml --tokens 6e9`。
- 建议：
  - 让 `check_data` 把高分文档的实际遍数报出来，即父源遍数加上切片遍数。
  - 如果重叠很多，有两个办法：
    - 用还没下载过的 FineWeb-Edu、FineMath 文件补一个只含新文件的高分切片。这要增加数据预算和 CPU 时间，**需要用户批准**。
    - 在退火里降低这两个切片的权重。这是改配置，**需要用户批准**。

### 8. 检查点：写 DONE 之前不 fsync；最新检查点读不出来时不会退回上一个；退火的分叉点写死在配置里，注释还建议手动删 step_00022000；里程碑检查点没有 optim.pt，不能当作真正的分叉点

- 严重度：低–中
- 可能性：低
- 证据：
  - `lm05b/train_utils.py:76–85`：依次是 `torch.save` → `os.replace` → 建 DONE，全程没有 fsync。
  - `train.py:81–92`：总是取最新的可续训检查点，加载出错就直接崩溃；重试时选的还是同一个，2 次重试几分钟就用完。
  - `a800x2_anneal.yaml:3` 写着 `rm -rf …/step_00022000`，第 9 行的 `init_from` 写死为 step_00022889。
  - `AGENTS.md:34` 允许加 token 延长阶段 1。延长后 KEEP 仍会保住旧的 22889，退火会悄悄从旧的终点分叉，不报任何错。
  - `lm05b/config.py:197` 的注释说里程碑用于 WSD 分叉；但 `a800x2_stage1.yaml:37` 的 `ckpt_keep_optim: 2` 会删掉它们的 optim.pt，从里程碑分叉只能用 reset_optimizer（`train.py:91`）。在接近峰值学习率时重置 AdamW 和 NorMuon 的状态，前几步的更新会偏大（推测）。
- 影响：
  - 宿主机掉电或内核崩溃时，可能留下一个有 DONE、内容却不完整的检查点；此后每次重试都会在加载时失败。
  - 手动删掉 22000，就去掉了阶段 1 末尾另一个完整的回退点，而磁盘空间其实很充裕（见“已核对”里的磁盘核算）。
- 如何验证：`ls -la /root/autodl-tmp/runs/a800x2_s1/ckpt/*/`；阶段 1 结束后确认 `step_00022889/meta.json` 里的 `step` 和 `total_steps` 都是 22889。
- 建议：
  - 保存时先对 model.pt、optim.pt、meta.json 和目录做 fsync，再写 DONE。
  - 最新检查点加载失败时，自动退回上一个可续训的检查点，并在日志里告警。
  - 启动退火前，断言 `init_from` 里 meta 的 step 等于阶段 1 的 total_steps。
  - 不要删 step_00022000。
  - 如果想从第 20000 步做分叉实验，要在第 20000 步存档之后、第 22000 步存档之前给它打 KEEP，多占约 2.2 GB，是否这样做由用户决定。
  - 其余都是改代码或运维操作，不改目标。

### 9. 系统盘只剩 3.8 GB：训练外壳不设置缓存目录和 TMPDIR，打包脚本用的是 /tmp；系统盘写满时，最先出问题的是下一次重启

- 严重度：低–中
- 可能性：低（自 12-25 16:02 起一直稳定在 3.8 GB，见 `decisions.md:33, 109`）
- 证据：
  - `run_train.sh` 和 `launch_stage1.sh` 都不 source `/root/autodl-tmp/lm05b_env.sh`。TRITON_CACHE_DIR、TORCHINDUCTOR_CACHE_DIR、HF_HOME 只在这个文件里设置（`scripts/env_setup.sh:12–21`），能否生效取决于启动它们的 shell 事先有没有 source。`agents/early_compare.sh:9–16` 同样没有 source。
  - `scripts/pack_wandb_offline.sh:7` 和 `agents/wandb_pack_loop.sh:11` 用 `mktemp -d`，临时目录在系统盘的 /tmp 下，每 30 分钟把全部离线 run 复制一遍。
  - `wandb_pack_loop.sh:7` 没有 `set -e`，cp 失败后照样 tar，并把不完整的包 mv 成 latest（`:13–16`）。
  - watchdog 对系统盘的告警线是 1.5 GB（`watchdog.py:136–139`）。
- 机制：
  - 正在运行的进程已经编译好内核，系统盘写满不会马上打断它。
  - 但任何一次重启（崩溃重试、换配比、启动退火）都要让 Triton 和 Inductor 写编译缓存。如果缓存目录在系统盘上，启动就会失败，2 次重试几分钟内用完。
  - 打包失败时，用户在 Mac 上同步到的 wandb 记录会不完整。
- 如何验证：按待核实第 2、6 条，查看训练进程的环境变量和 /tmp、~/.cache 的大小。
- 建议：
  - 在 `lm05b_env.sh` 里加上 `export TMPDIR=/root/autodl-tmp/tmp`，并让 `run_train.sh` 和 `early_compare.sh` 一开头就 source 它。
  - 打包脚本把临时目录放到数据盘，并且只在 cp 和 tar 都成功后才替换 latest。
  - 这些都是改脚本，不改目标。部署时按第 2 条，先写新文件再 `mv`。

## 待核实（都在实例上执行，全部只读）

1. **实例上的代码是否与工作副本一致**：`cd /root/autodl-tmp/lm05b && sha256sum lm05b/train.py lm05b/train_utils.py lm05b/data/loader.py lm05b/model/{model,layers,gdn}.py lm05b/optim/{build,normuon}.py lm05b/config.py scripts/{run_train,launch_stage1}.sh | awk '{print substr($1,1,16), $2}'`。工作副本的值依次为：train.py `95716f6396ca54bd`，train_utils.py `1a56e394a9050780`，loader.py `e40eca674cdb92bc`，model.py `074023a79c10a794`，layers.py `8d2a521e3767ca46`，gdn.py `ea2c498b57c43257`，build.py `d361c4ddc83b6133`，normuon.py `0693919de2b59fb2`，config.py `a9c307e2083a7b0e`，run_train.sh `74c67a54295b87e8`，launch_stage1.sh `f67c0a30b8fb41a7`。
2. **进程、会话和环境变量**：
   - `ps -eo pid,ppid,pgid,sid,tty,lstart,cmd | grep -E 'launch_stage1|run_train|torch.distributed.run|early_compare|wandb_pack|watchdog' | grep -v grep`
   - `for p in $(pgrep -f scripts/run_train.sh); do tr '\0' '\n' < /proc/$p/environ | grep -E '^(AUTO_SHUTDOWN|MAX_RETRIES|TRITON_CACHE_DIR|TORCHINDUCTOR_CACHE_DIR|HF_HOME|TMPDIR)='; done`
3. **自动关机开关和定时任务**：`ls -la /root/autodl-tmp/lm05b_agents/ | grep -E 'ARM_IDLE|READY'`；`crontab -l`。
4. **第 1497 步换配比是否安全**：`stat -c '%y %n' /root/autodl-tmp/data/tok/{fineweb_edu,zh_fineweb_edu,code,finemath,wiki}/meta.json`。五个时间都应早于 2026-12-26 00:22。
5. **切片与主源的重叠**：`python3 -c "import json;r='/root/autodl-tmp/data/tok/';a=set(json.load(open(r+'fineweb_edu/meta.json'))['inputs']);b=json.load(open(r+'fineweb_edu_score4/meta.json'))['inputs'];print(len(set(b)&a),len(b))"`。把路径换成 finemath 和 finemath4 再跑一次。
6. **系统盘占用**：`du -xsh /tmp/* /root/.cache/* /root/.triton 2>/dev/null | sort -h | tail -15`；`df -h / /root/autodl-tmp /dev/shm`。
7. **退出码映射**：按第 2 条的一行命令或日志 grep 确认。
8. **wandb**：在 Mac 上 `wandb sync` 两个 run id 相同的离线目录后，确认第 1497 步前后在同一条曲线上。W&B 文档说同一 run 的多个文件会按开始时间依次同步（[文档](https://docs.coreweave.com/products/wandb/ref/cli/wandb-sync.md)），但社区里有旧版本同步后只更新部分图表的报告（[社区帖](https://community.wandb.ai/t/wandb-resumed-offline-runs-arent-updating-when-synced/4188)）。
9. **AutoDL 关机后 GPU 是否保留、能否随时开机**（第 1 条里的推测）：查看 AutoDL 控制台或“容器实例”文档。

## 已核对、未发现问题（供汇总时去重）

- **文档边界**：
  - 每篇文档写成 [<|endoftext|>] + 文本（`lm05b/data/prepare.py:69–71`）；每行的第 0 位也算作段的开头（`lm05b/model/layers.py:119–138`）。
  - GDN 以 cu_seqlens 调用 fla，初始状态为 None（`gdn.py:180–186`）；短卷积和 FA2 varlen 用同一套 cu_seqlens（`gdn.py:214–219`、`layers.py:232–244`）。
  - 所以递归状态在文档边界清零，注意力不跨文档，卷积窗口也不跨文档。CPU 上整模型的文档隔离有测试（`tests/test_model.py:32–58`）。
- **loss**：
  - 每个窗口取 T+1 个 token，输入和目标错开一位（`loader.py:133–134`）；训练中没有 padding。
  - 跨 rank、跨累积步都按全局有效 token 数归一（`train.py:146–156`）。
  - 分隔符既是下一篇的开头，也是上一篇最后一个 token 的预测目标（相当于 EOS）；BPB 不计入分隔符（`train_utils.py:217–221`）。
- **注意力层的实现与配置一致**：partial RoPE 在 256 维里旋转 64 维，θ = 1e6；qk_norm（零中心 RMSNorm）放在 RoPE 之前；输出门控是逐元素 sigmoid。这些都与配置和 HF Qwen3.5 的布局一致（`layers.py:55–91, 311–348`）。
- **续训状态**：
  - 学习率和 Muon 动量都只取决于步数（`lm05b/optim/build.py:105–130`）。
  - 优化器、ZClip 和加载器游标都存进了检查点（`train_utils.py:77–80`）。
  - 训练中没有随机算子，不需要保存 RNG 状态。
  - 两个 rank 各取同一套全局分配中互不重叠的部分（`loader.py:126–128`，有测试）。
  - 信号停机的标志通过 all_reduce 在两卡间同步（`train.py:206–210`）。
- **检查点清理**：
  - 阶段 1 末尾的 step_00022889 保存时属于最新 2 个，会保留 optim.pt，之后再打 KEEP；5000 步的里程碑都会保留。
  - 退火只在启动时读一次 init_from；退火自己的清理只作用于它自己的 run_dir。
- **数据盘够用**：
  - 阶段 1 结束时检查点共约 18.4 GB（4 个里程碑和 21000 只留权重，22000、22889 完整），比现在多约 8 GB，剩约 52 GB。
  - 退火稳定时占 3 × 2.0 + 4.2 = 10.2 GB，存档那一刻再多 4.2 GB，剩约 37 GB；平均和导出另需约 3 GB，足够。
- **early_compare 的副作用**：在 GPU 1 上运行约 10 分钟，训练因此多花约 4 分钟（`decisions.md:110`），输出写在数据盘；第 6000 步的那对比较完就退出。

## 总体判断

模型、loss、文档边界和续训状态恢复的代码逐项核对过，没有发现会让结论失效的错误；阶段 1 大概率能按计划跑完，数据盘也够。
主要风险在阶段衔接和无人值守：阶段 1 结束后没有程序接着启动退火；照注释启动的退火会在评测前关机；退出码 3 被 torchrun 改成 1；训练进程消失不会告警。这些会浪费数小时到一天以上的算力，但不会毁掉结果。
如果继续调配比：保持源名和顺序不变，不要往现有源的目录里追加数据（否则会悄悄重复或跳过数据）；判断效果看各领域的验证 BPB，不看训练 loss。
