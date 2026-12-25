# 决策记录


- 2026-12-25 13:18 决策：在本实例执行两卡 lm05b 计划（0.5B 混合架构，30B token）；九个智能体全部由 Claude 担任，状态由 watchdog 每分钟写入 status.json。
- 2026-12-25 13:20 环境：venv 建在数据盘 /root/autodl-tmp/envs/lm05b（复用镜像的 torch 2.9.0 / CUDA 12.8），新增 flash-linear-attention 0.6.2、transformers 5.27.1；全部缓存放数据盘，系统盘只剩约 4 GB。
- 2026-12-25 13:29 环境：发现 `torchrun` 是系统脚本，worker 进程看不到 venv 里的 fla，GDN 悄悄退回逐步递推的参考实现并爆显存。改为 `python -m torch.distributed.run`，并让 CUDA 上缺少 fla 时直接报错。
- 2026-12-25 13:42 框架：逐核剖析显示 FlexAttention 在 head_dim=256 的反向占一步的 54%（715 ms）。镜像里的 flash_attn 包缺少 CUDA 库，改用 PyTorch 自带的 FA2 varlen 内核（aten::_flash_attention_*），并把 q/k 的 L2 归一化放进 fla 内核、交叉熵改为分块融合（前向同时算梯度）。单步 1445 ms → 566 ms（16K token）。
- 2026-12-25 14:00 闸门 G0 通过：两卡 DDP 实测 30.0k token/s/GPU、MFU 34.2%、峰值显存 51.2 GB（micro_bsz 4；8 会爆显存，配置已改为 4，累积 16 步凑 1M token 的全局批）。GPU 测试 7/7、CPU 测试 70 项全过。
- 2026-12-25 14:03 数据：分词器样本由 3e9 字符降到 1.5e9。3e9 时 BPE 训练常驻内存已到 188 GB 且仍在涨（中文长串让唯一预分词数暴增），容器上限 240 GB，提前中止以免 OOM。另：nproc 受 OMP_NUM_THREADS=8 影响，实际 CPU 配额是 28 核，分词改为每 lane 4 个 worker × 多线程。
- 2026-12-25 14:10 训练：tiny 消融改为每张卡各跑一组单卡实验（scripts/ablations_parallel.sh，认领机制防重复），队列 P0+P1 共 16 组；lm05b_agents/pipeline.sh 在 ABL_DATA_READY 出现后自动启动，并顺带下载 a14 所需的 FinePhrase（0.25B token）。
- 待用户决定：阶段 1 需要约 44–46 GB 数据盘空间（30 GB 分词数据 + 两份 4.5 GB 检查点 + 余量），现剩 46 GB，过紧。建议删除 /root/autodl-tmp/models/Qwen3-VL-32B-Thinking（63 GB，可从 ModelScope 重新下载）。未经同意不删除任何已有数据。
- 2026-12-25 14:25 决策（用户 14:18 同意“删除历史内容，保留最佳训练结果”）：删除可重新下载或可重建的历史内容，共约 74 GB——models/Qwen3-VL-32B-Thinking（63 GB，ModelScope 可重下）、空目录 models/GRPO-TCR-Qwen3-4B、latent_recurrent_depth/data（8.1 GB 分词数据与缓存，可由项目脚本重建）、extra_data（2.1 GB，virl39k / multimodal-open-r1-8k-verified / GEOQA 下载数据集）、lrd-modelscope-cache（0.5 GB，Huginn 模型缓存）、lrd-eval-env（0.4 GB 虚拟环境）、.Trash-0。保留：geo3k round_4 best_hf（最佳模型 8.3 GB）、各轮日志与指标、latent_recurrent_depth 的 outputs 与代码文档、analysis、n5、recurrent_* 与全部代码。
- 2026-12-25 14:30 框架：短卷积改用 fla 的 causal_conv1d 内核（文档边界作 cu_seqlens），对掩码参考实现的 GPU 测试 3/3 通过。单卡一个 micro-step（16K token）566 → 456 ms，MFU 33.1% → 41.1%，峰值显存 54.9 → 37.2 GB；两卡 2188 → 2023 ms/step，MFU 34.2% → 37.0%。
- 2026-12-25 14:35 训练：显存降下来后 micro_bsz 8 不再爆显存：两卡 1965 ms/step、33.3k token/s/GPU、MFU 38.1%、峰值 67.4 GB；开 expandable_segments 速度相同（1962 ms）。阶段 1 与退火改为 micro 8（全局批仍为 1M token），run_train.sh 默认开 expandable_segments；真实数据前 200 步峰值若超过约 74 GB 就退回 micro 4。按 38% MFU，阶段 1 约 4.2 天、退火约 1.0 天，加消融共约 5.7 天，不再需要 20B+5B 的缩减方案。
- 2026-12-25 14:40 数据：分词器（64K 词表，样本 1.5e9 字符）训练完成。审计 bytes/token：英文 4.33、中文 5.04（约 1.68 字/token）、代码 4.23、数学 2.54、中文维基 3.91，均高于复训阈值（英文 4.0、中文 3.0），不复训。
- 2026-12-25 14:50 数据：第一遍的 lane B 在 ModelScope 列目录时读超时退出（fetch.py 的列目录请求没有重试），lane A 正常。补丁 7：列目录请求按 5/10/20/40/80 秒退避重试；一个数据源失败后整源重跑（可续跑）；prepare_data.sh 新增 LANES=a/b，可单独重跑一条 lane。lm05b_agents/data_resume.sh 先单独重跑 lane B，等原第一遍结束后重跑 run_data.sh。
- 2026-12-25 14:50 训练：磁盘宽裕后，阶段 1 检查点改为保留最近 3 个（最新 2 个含优化器状态，可续训）加每 5000 步一个只含权重的里程碑，峰值约 24 GB。
- 2026-12-25 14:55 上传：按用户要求整理 GitHub（ds-new/LLM_test）上传包：代码、报告、过程日志、图和结论；只写上传命令，由用户自己推送。
- 2026-12-25 14:47:42 数据：lane B 单独重跑（LANES=b）；原第一遍继续跑 lane A
- 2026-12-25 15:00 框架：补丁 8 修正 profile_step 的内核分组（FA2 的 flash_* 内核曾被关键字 fla 算进 GDN），并加测试；第 2 次综合报告写入 reports/2026-12-25_1500.md。
