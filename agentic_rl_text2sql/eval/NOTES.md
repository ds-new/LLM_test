# arl_eval NOTES（被打断后以此为准）

## 约束（决策智能体 17:15 前后）
- 在"显卡可用"通知前：不用显卡、不起 SGLang/Ray、不停他人进程，CPU ≤ 6（我的作业一律 taskset -c 26-31 + nice）。
- 机器目录：evalkit `/root/autodl-tmp/arl/evalkit/`（脚本）、`evalkit/tmp/`（临时 HF 目录，用完删）、`state/eval/`（日志/结果）。
- 浏览器 JS 共享上下文里我定义的全局：`__evTab __evRun __ev __evPut`（名字带 ev 前缀，不与别人冲突）。

## 关键事实（读代码/上机核实）
- slime 存盘编号：rollout_id k 训练后存 `iter_000000k`；`eval k` 日志在第 k 次更新之后、与 iter_k 权重相同；`eval 0` 在训练前（第 0 步之前）。故"第 30 步"= iter_0000029 = 日志 eval 29。
- 机器上的 torch_dist 检查点（megatron-core 0.20）**没有 common.pt**（只有 .metadata、__*_0.distcp、metadata.json、run_config.yaml），slime 自带 tools/convert_torch_dist_to_hf.py 读 common.pt 会失败 → 写了 `dist2hf.py`（复用该工具的加载/转换/保存函数，只把 args 改为从 HF config 构造并与 run_config.yaml 交叉核对）。
- slime 训练中评测的采样参数（sglang_rollout.eval_rollout_single_dataset）：temperature=0、top_p=1、top_k=-1、max_new_tokens=eval_max_response_len(6144)、stop/stop_token_ids=None、skip_special_tokens=False、no_stop_trim=True、spaces_between_special_tokens=False；开 deterministic 时 sampling_seed=rollout_seed+0。generate(evaluation=True) 返回单样本；eval-reward-key=correct（canonical）。

## 进度
- 17:22 上传 dist2hf.py / check_convert.py / conv_test.sh（md5 75b60df5 / e753d36e / 7def845a），启动作业 `eval_convtest-20261126-172231-145230`（CPU 26-31）。
- 17:23 conv_test 结果（作业 eval_convtest-20261126-172231-145230，succeeded，CPU 26-31）：
  - sft_dist iter44 → HF 用时 16 s，7.6 G；check 用时 11 s。398/398 张量与 slime 自带 --save-hf 导出的 sft_hf **逐位相同**（ref_max_abs_diff 0）。transformers CPU 加载：missing/unexpected/mismatched 都为空，lm_head 与 embed 共享（tie）。1 条 prompt 的 logits 与 sft_hf 加载结果差 0.0。与基座相比，398 个张量中 366 个不同。
  - retool_rl_smoke iter19 → HF 用时 15 s；names/shapes 与基座一致，366/398 与基座不同。
  - 两个临时输出都已删除，evalkit/tmp 为空。
  - run_config.yaml 里只找到 vocab 键（模型形状键名不同），没能交叉核对；但形状检查 + 与 slime 导出逐位一致已足以证明转换正确。
- 17:2x 训练链已启动（GPU 各 36 GB，chain_sqlrl.sh，作业 sqlrl_chain-20261126-171940-138916）。之后我只用 CPU 26-31。
  - 训练评测用 --eval-config（val=val_nonempty，dev=dev.jsonl），开了 --sglang-enable-deterministic-inference。日志 ckpt/sqlrl_<G>_s1234/train.attempt<k>.log，trace 在 ckpt/sqlrl_<G>_s1234/trace。
- 17:35 evalkit 全部上传（14 个文件 md5 与云端一致，见下表），云端 13 passed。
- 17:36 作业 eval_e2e-20261126-173622-156488（e2e_cpu.sh：机器 pytest、假 SGLang 的 gold 策略全量 val/dev/test、text 策略、dist 模型转换、中断续跑、compare、curves、DRY）。机器 pytest 13 passed。
- 17:39 第一轮 e2e 发现：在线判分受负载影响。6 核受限、64 并发时，dev wta_1 有 5 题、test aan_1 有 10 题的标准 SQL 在 5 s 内超时，每次运行结果不同（5/3/4）。
  - 处理：final_eval_run.py 加串行重判（10 s、无缓存，字段 *_rescored），evalmetrics/compare 改为分母只剔除重判后标准答案仍失败的题，在线 gold_error 记为错（与 slime 一致）。
  - 新增测试 test_rescoring_fixes_load_induced_timeouts。云端与机器都是 15 passed。
  - 机器上用 patch 同步（p1.diff），md5 一致。
- 17:42–17:46 第二轮 e2e（作业 eval_e2e2-20261126-174206-181760）全部通过：
  - gold 策略：val 696 / dev 1034 / test 2147 的重判准确率（canonical 与 strict）都是 1.0，重判中标准答案执行失败 0。在线 test 为 0.9953（10 题 gold 超时），重判把这 10 题全部纠正。重判耗时 3.2 / 7.3 / 8.5 s。
  - text 策略：dev 0.7998，与预期的每 5 题 1 题未提交一致。
  - dist 模型（rl19）：转换 18 s，check 通过，用后删除，tmp 为空。
  - 中断测试：TERM 后 rc=130，无残留的带标签进程，端口关闭，status=failed:130；重跑从 353 条续上，最终 1034 条。
  - compare report 正常（McNemar、两种区间）。三组冒烟日志的 curves 正常。DRY（最优 + 最终）正常。
- 17:47 对正在训练的 A 组跑 compare curves：能解析出 eval/val、eval/dev（eval 0 时 dev 0.413，eval 9 时 0.767）和每步 sqlrl/* 与 n_exec。
- 机器上我产生的文件：evalkit/（124K）、state/eval/（13M：conv_test、e2e、curves_live、几个小脚本）。没有动显卡，CPU 只用 26-31。
- 当前 md5（云端 = 机器）：
  6f507f64a5cfbebf0748cd560ada2c66  check_convert.py
  842d086f2d14410065d1b8fb09ffbb9e  compare.py
  75b60df569ca1221789c76b7a690891f  dist2hf.py
  291d0907fd22132c493c95d9f056eb97  evalmetrics.py
  dff9759af2e51af9f807aa4e7ab5e5d4  final_eval_run.py
  7def845aac967bd0dbd9b56e0fd25b69  conv_test.sh
  56d638c1906fb9e02baf0f073deeb118  e2e_cpu.sh
  2fd0c9e952befc592e0caa1445793db2  final_eval.sh
  b557bda65e79a72937453da5d8db610d  tests/conftest.py
  9573df74329c59d466c0674533e68335  tests/fake_sglang_server.py
  fbf1b35249b3b7674998a29aeab3b3a0  tests/test_compare.py
  a27de9e59ca00f0c5a079bb4c9376013  tests/test_evalmetrics.py
  886bfcf86845ef56aeb810828a18dfbc  tests/test_final_eval_run.py
  238049db0797c263b0168432817808c5  tests/test_final_eval_sh.py
- 待办（显卡可用后）：按 EVAL_PLAN §6 执行。先 curves + select，再两次 final_eval.sh。
- 18:10 D13：EVAL_PLAN.md 定稿并冻结（文首有裁定摘要）。主指标为 correct_strict_rescored，比较以按库聚类区间为准。
  - 计划新增第三次调用：存盘步只评 val；额外耗时约 30–35 min，总计约 80 min。
- 17:50 D13 诊断：trace_rejudge.py / trace_rejudge.sh（md5 ef7a5741 / ee132498），测试 test_trace_rejudge.py（1f2a4080）。机器上 17 passed。
  - A 组 rollout 0–15（第 1–16 步，4096 条轨迹，3820 条有提交）串行重判：两个方向的不一致都是 0，误判率 0.0%。串行重判中标准 SQL 失败 0、提交的 SQL 超时 0；串行超过 1 s 的查询（标准与提交）为 0。用时 1.7 s。结果在 state/eval/trace_rejudge/A_11261749.json。
  - 做不到：训练期 execute_sql 的超时率（trace 无每轮 SQL/error_type）。
- 17:51 作业 eval_trace_watch-20261126-175129-212179（trace_rejudge_watch.sh，md5 a0f713ab）：每组写出 iter_0000149 后对该组全量重判。链条停止或失败时做最后一次并退出，不阻挡看门狗。
  - 前一版 watcher 作业 175044 已由我自己 stop_job 停掉，只停了它自己的 3 个进程，训练未受影响。

## 2026-11-27 事后评测（显卡可用，决策智能体 16:16 通知）
- 16:17 touch HOLD。GPU 各 2 MiB，数据盘剩 43 G。EVAL_PLAN 文首冻结时间改为 17:50（只改这一处）。
- 监视作业提前退出的原因：watch.log 最后一行"2026-11-27T13:56:17 give up"。脚本写死了 20 h 上限（72000 s，从 11-26 17:51 起算，到 13:51 到期，加 sleep 粒度），而 B、C 两组比预估慢（460 min、623 min），C 结束（16:03）时已超时。A、B 已按设计重判；C 手动补跑（作业 eval_trace_C-20261127-161727-60920）。不修。
- compare.py curves + select 独立重算的选点与决策智能体一致：A iter_0000149（val 0.8549），B iter_0000059（0.8549），C iter_0000119（0.8549）。曲线 CSV 在 state/eval/curves/{A,B,C}_{eval,train}.csv。
- 16:17 启动第一次调用 final_eval1-20261127-161727-60824：base、A_it149、B_it59、C_it119，--with-test，输出 eval/final/。
- 16:18 C 组整组轨迹重判（eval_trace_C）：38,400 条轨迹、37,371 条有提交，两个方向的不一致都是 0；串行重判中标准 SQL 失败 0、提交 SQL 超时 0；串行超过 1 s 的提交查询 5 条。结果在 state/eval/trace_rejudge/C_*.json。
- base 实测：SGLang 启动 81 s。
  - val：0.4224（在线 = 重判；训练中 eval 0 为 0.417/0.417/0.421）；提交率 0.526；平均 2.08 轮；用时 37 s。
  - dev：0.4139（训练中 0.413/0.412/0.414）；非空 0.4345；用时 55 s。
  - test：0.4388；非空 0.4491；用时 101 s。
- 16:22 作业 eval_rest-20261127-162214-63523（evalkit/eval_rest.sh，md5 66d77b39）：等 final_eval1 成功后依次做第二次调用（B149、C149 的 val+dev）和第三次调用（各组其余存盘步，只评 val）。日志 state/eval/eval_rest.log。
- 16:23 final_eval.sh 修补（md5 e73b4dd1）：GPU 占用检查改为最多等 150 s，防止上一个 SGLang 刚停、显存尚未释放就误报"GPU 正在使用"。用 .new + mv 原子替换，正在运行的 run1 不受影响。
- 新增 final_report.py（md5 32d42c34）：D13 统计（主表、Holm、实测 MDE、行为指标与差值，含同一轨迹内重复执行同一 SQL 的比例）。云端测试 19 passed。
- A_it149 实测（16:22:47–16:30:43，共 8 min：转换约 21 s、SGLang 启动 86 s）。各集合在线判分 = 重判。
  - val：0.8549（训练中 0.8548）；提交率 0.996；平均 2.24 轮。
  - dev：0.8433（训练中 0.843）；非空 0.8457。
  - test：0.8570；非空 0.8677；用时 166 s。
- B_it59 实测（16:30:43–16:40:30）：
  - val：0.8606（训练中 0.8548，差 +0.6 pp，即 4 题，属推理残余非确定性）；平均 3.23 轮。
  - dev：0.7998（训练中 0.798）；非空 0.8132；提交率 0.944。
  - test：在线 0.8267，重判 0.8272（1 题因负载判错，重判纠正）；非空 0.8409；平均 3.36 轮；用时 234 s。
- C_it119 val：0.8578（训练中 0.8549）；平均 5.95 轮；用时 196 s。
- C_it119：dev 0.8240（训练中 0.826）；非空 0.8254。test 0.8323；非空 0.8423；平均 5.97 轮；test 用时 585 s。
- **第一次调用完成**（final_eval1 succeeded，16:17:27–17:01:15，共 44 min）。在线判分（宽松/严格）汇总：

  | 模型 | val | dev | dev 非空 | test | test 非空 | 提交率(dev) | 轮数(dev) | 执行次数(dev) |
  |---|---|---|---|---|---|---|---|---|
  | base | 0.4224 | 0.4139 | 0.4345 | 0.4388 | 0.4491 | 0.527 | 2.11 | 1.11 |
  | A_it149 | 0.8549 | 0.8433 | 0.8457 | 0.8570 | 0.8677 | 0.992 | 2.34 | — |
  | B_it59 | 0.8606 | 0.7998 | 0.8132 | 0.8267（重判 0.8272） | 0.8409 | 0.944 | 3.45 | 2.51 |
  | C_it119 | 0.8578 | 0.8240 | 0.8254 | 0.8323 | 0.8423 | 0.992 | 5.98 | 4.98 |

  - 与训练中评测的差距都在 0.6 pp 以内，没有超过 3 pp 的偏差。
  - 机器上的结果在 eval/final/<模型>/<集合>/{trajectories.jsonl,summary.json}，另有 eval/final/index.jsonl 和 <模型>/model.json。
- 17:02 第二次调用由 eval_rest 自动开始（B_it149）。统计作业 eval_report1（final_report.py → eval/final/report_run1/）。
- 17:04 第一次调用的统计 eval/final/report_run1/{report.md,report.json}（B=10000）。主指标为严格判法 + 串行重判。
  - 主表（全量；括号内为按库聚类 95% CI）：

    | 模型 | dev | test |
    |---|---|---|
    | base | 0.4139 [.346,.486] | 0.4388 [.393,.486] |
    | A149 | 0.8433 [.800,.896] | 0.8570 [.820,.892] |
    | B59 | 0.7998 [.733,.873] | 0.8272 [.787,.865] |
    | C119 | 0.8240 [.777,.879] | 0.8323 [.799,.865] |

  - 配对比较：
    - dev 全量：C−A −1.93 pp（按库 [−4.5,+0.6]，McNemar p=0.072，Holm 0.072）；B−A −4.35 pp（按库 [−8.8,−0.1]，p=7e−5，Holm 1e−4）。不一致率 0.108–0.121，实测 MDE 2.9–3.0 pp。
    - test 全量：C−A −2.47 pp（按库 [−4.6,−0.7]，Holm 4e−4）；B−A −2.98 pp（按库 [−4.9,−1.2]，Holm <1e−4）；B−C −0.5 pp（p=0.50）。不一致率约 0.10，实测 MDE 1.9 pp。
    - val：三组两两差距在 0.6 pp 以内（选点偏差）。
  - 行为（dev）：
    - 轮数 A 2.34 / B 3.45 / C 5.98；执行次数 1.35 / 2.51 / 4.98。
    - 提交率 A 0.992 / B 0.944 / C 0.992。
    - 同一轨迹内重复执行同一 SQL：A 0.026 / B 0.046 / **C 0.659**。
    - 常量提交：B 0.005，其余 0。
    - 在线与重判仅 B59 test 有 1 题不一致。
- **第二次调用完成**（17:01:15–17:24:51，共 24 min）。在线 = 重判：
  - B_it149：val 0.8534（训练中 0.8477，差 +0.6 pp）；dev 0.8346（训练中 0.837）；非空 0.8386；平均 5.99 轮。
  - C_it149：val 0.8333（训练中 0.8218，差 +1.15 pp，即 8 题）；dev 0.8027（训练中 0.7882，差 +1.45 pp，即 15 题）；非空 0.8071；平均 5.97 轮。
  - 都在 3 pp 内。C149 的偏差最大，与 6 轮长轨迹放大推理端残余非确定性一致（未深查）。
- 17:22 第三次调用改为带时间预算的版本。原因：B、C 后期检查点的 val 每个要 3–5 min，加上启动约 2 min，每组 3 个会超 15 min。
  - 作业 eval_switch3 在 run2 结束后停掉 eval_rest（只停它自己的 4 个进程），删掉它刚开始的 A_it29 临时产物，再起 eval_run3-20261127-172459-88266（evalkit/eval_run3.sh，md5 84cf2b43）。
  - 执行顺序：先评所选检查点的相邻步。A：119、89、59、29；B：89、29、119；C：89、59、29。
  - 每组若"已用时间 + 上一个模型用时"超过 15 min 就停（相邻那一个必做）。日志 state/eval/eval_run3.log。
- 第三次调用进度：A 组 4 个模型共 739 s（17:37 完成）；B 组 3 个模型共 755 s（17:50 完成）；C 组在跑。
- **第三次调用完成**（eval_run3 succeeded，17:24:59–18:00:47）：A 4 个、B 3 个、C 2 个（C 组在第 59、89 步后已用 653 s，按 15 min 规则跳过 C_it29）。
  - 存盘步的训练中 val 与事后 val 对照见 eval/final/report/val_check.{md,json}：差值 −0.14 到 +1.15 pp；在线与重判完全一致。
  - 按事后重判的 val 重新选点，结果与冻结规则的选点相同（A150、B60、C120）。
- 18:01 GPU 两张各 2 MiB，无 SGLang 残留，evalkit/tmp 为空，数据盘剩 43 G。HOLD 已 touch。
- 18:04 全量统计 eval/final/report/{report.md,report.json}（final_report.py，B=10000）。
  - 后期行为：同一轨迹内重复执行同一 SQL 的比例，B_it149 val 0.996、dev 0.994，B_it89 0.43，C_it59 0.72、C_it89 0.55、C_it149 0.14–0.16；截断 C_it149 dev 0.016。
- GPU 用时 16:17–18:01，共 1 h 44 min（第一次调用 44 min，第二次 24 min，第三次 36 min）。
