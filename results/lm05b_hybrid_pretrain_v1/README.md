# lm05b 的运行记录（2026-12-25 起）

[lm05b_hybrid_pretrain](../../lm05b_hybrid_pretrain/README.md) 在 AutoDL 2 × A800 上的一次运行。最近一次上传（2026-12-27 10:25）时，阶段 1（24B token，22,889 步）训练中：12-27 08:05 用衰减补丁从第 7671 步续训，第 1497 步起英文网页占比从 0.42 提到 0.55。先看 [REPORT.md](REPORT.md)（第 12 节为 12-27 01:30 复查，第 11 节为红队审查，第 10 节为阶段 1 训练曲线，第 9 节为 G1），每次检查的细节在 agents/reports/。

| 路径 | 内容 |
|---|---|
| [REPORT.md](REPORT.md) | 运行报告。第 12 节为 12-27 01:30 复查（梯度范数、第 0 层衰减率、补丁改版）；第 11 节为红队审查摘要；第 10 节为阶段 1 训练曲线（训练 loss、各领域验证 BPB）与 Pythia 同 token 对照；第 9 节为 tiny 消融、闸门 G1 与阶段 1 启动；第 1–8 节为第一阶段：结论、吞吐优化的过程与内核分解、两卡基准、分词器审计、数据故障与修复、磁盘清理、计划复核、建议 |
| figures/ | 图 1 单卡吞吐优化（MFU 与内核分解），图 2 两种词表的分词效率，图 3 阶段 1 训练 loss，图 4 阶段 1 各领域验证 BPB，图 5 梯度范数与第 0 层衰减率 |
| tables/ | 第一阶段：`single_gpu_profile.csv`（四个单卡配置，内核分组已更正）、`two_gpu_bench.csv`（五次两卡基准）、`tokenizer_vs_qwen3.csv`；tiny 消融：`seed_noise_tiny_a0.csv`、`ablation_progress_*.csv`、`g1_final.csv`（G1 终表）；同算力基线：`pythia410m_baseline.csv`、`pythia410m_vs_paper.csv`；同级公开模型：`public_sub1b_training.csv`、`public_sub1b_metrics.csv`；`timeline_estimate.csv`（时间表，第 8 版）、`stage1_mix_switch.csv`（第 1497 步改配比后各源的 token 数）；阶段 1：`stage1_train_curve.csv`（每 10 步的训练 loss、梯度范数、学习率比例、100 步平均和 ZClip 阈值）、`stage1_val_bpb.csv`（每 1000 步的各领域验证 BPB）、`early_compare_step4000.csv`、`early_compare_step6000.csv`（第 4000、6000 步与 Pythia step2000、step3000 的文本 BPB）、`stage1_gdn_decay_heads.csv`（第 0 层失控头与其他层的衰减率 A） |
| public_baselines_sub1b.md | 0.5B 级公开基座模型的训练量与评测指标（同一口径下与 lm05b 对比） |
| agents/AGENTS.md | 智能体章程：九个日常智能体加红队的分工、阶段与闸门、自动动作 |
| agents/redteam/ | 四份红队原始报告（训练动力学与优化、数据与评测、代码与工程、目标与计划），核实结果见 agents/reports/2026-12-26_2130_redteam.md；`decay_patch_v2.diff` 是 12-27 08:05 部署的衰减补丁（上限 620、每步对数衰减下限 −20、z-loss 1e-4）；`rt_patch_v2_0830.md` 是部署时的红队审查，核实结果见 agents/reports/2026-12-27_0830_redteam.md；`patch_v3.diff` 是 12-27 09:25 暂存、尚未部署的 v3（启动配置比对、衰减参数日志、run_train.sh 状态文件），`rt_patch_v3_0900.md` 是它的红队审查原文，处理见 agents/reports/2026-12-27_0925_patch_v3.md；`rt_check_0940.md` 是 09:40 定时检查的红队复核原文，核实见 agents/reports/2026-12-27_0940.md |
| agents/decisions.md | 决策记录（13:18 起，含用户同意的删除清单与每次改动的理由） |
| agents/reports/ | 每次定时检查的综合报告，九个智能体各一节：12-25 14:10、15:00、16:00、16:45、18:05、19:58、21:15，12-26 00:00（G1 与阶段 1 启动）、02:25、05:45、06:30（改配比）、11:30、17:30，21:30 红队审查，12-27 01:30、03:30、04:35、05:40、07:00、08:10 |
| agents/status.json、status_history.jsonl | watchdog 每分钟写的状态（GPU、磁盘、任务、日志尾部）及其历史 |
| agents/pipeline.sh、run_data.sh、data_resume.sh | 两次检查之间的常备指令：数据两遍、数据冻结后自动开消融、lane B 故障后的恢复 |
| agents/tokenizer_vs_qwen3.py | 与 Qwen3 词表在同一批文档上对比 bytes/token 的脚本 |
| agents/abl_start.sh、abl_queue.sh、abl_pass2.sh | tiny 消融的启动、两卡排队和补跑 |
| agents/download_pythia.py、run_pythia_baseline.sh、run_pythia_cloze_fp16.sh、extract_pythia_fp16.py | Pythia-410M 同算力基线：下载中间检查点、文本 BPB 与完形评测、fp16 重测和结果整理 |
| agents/wandb_pack_loop.sh | 每 30 分钟把离线 wandb 记录按 project 打包 |
| agents/early_compare.sh | 阶段 1 中途与 Pythia 同 token 量对照：第 4000 步对 step2000、第 6000 步对 step3000，只测文本 BPB |
| tokenizer/ | `fertility.json`（训练时的审计）、`fertility_vs_qwen3.json`、`tokenizer_config.json`；`tokenizer.json`（5.2 MB）另附，见下 |
| logs/bench_main_2gpu*.log | 两卡吞吐基准：最初的 FlexAttention、G0、短卷积内核、micro 8、expandable_segments；`bench_main_2gpu.log` 是第一次两卡基准（未指定 micro-batch，bench 默认 8；FlexAttention），显存溢出 |
| logs/profile_main_*.log | 单卡逐内核剖析：Flex、SDPA、FA2、短卷积内核；`profile_main_mb8_fa2.log` 是短卷积换内核之前 micro 8 的显存溢出 |
| logs/pytest*.log | 实例上的 CPU / GPU 测试 |
| logs/data_main.log、prepare_lane_a.log、prepare_lane_b.log、data_resume.log | 数据下载、分词器训练与分词；lane B 的超时报错在 `prepare_lane_b.log` |
| logs/pipeline.log、watchdog.log | 常备指令与 watchdog 的启动记录 |

没有上传的：下载的原始数据、分词后的分片、检查点（阶段 1 的检查点在实例上）。wandb 只有离线记录，打包在实例的 autodl-tmp/wandb_offline/（消融一个包、阶段 1 一个包），下载后用 `wandb sync` 上传。

`tokenizer.json` 由上传命令里的可选一步从实例取回，放在 `tokenizer/tokenizer.json`；有了它，就能用同样的分词器复现数据分片。
