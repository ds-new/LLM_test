你是独立红队复审员，复审 lm05b 项目完形评测的修订版脚本和登记草稿，在它们放上实例运行之前。上一轮复审（另一个红队实例）的记录在 /home/claude/sync/s0830/rt_check_0830.md（阻断 1、重要 6、次要 10）；主智能体说全部采纳并改写了脚本。你没参与编写。记录用中文写到 /home/claude/sync/s0900/rt_check_0930.md。

## 背景
- 约 0.5B 的混合结构模型（Qwen3.5 结构，18 层 Gated DeltaNet + 6 层门控注意力），AutoDL 2×A800 上训完（阶段 1 到第 22889 步，退火到第 28612 步，约 300 亿 token，12-31 03:29 结束），GPU 空着。用户 12-31 08:23：“补充完善实验报告，需要使用gpu的实验继续进行”。
- 规则依据：容器 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/decisions.md（实例 /root/autodl-tmp/lm05b_agents/decisions.md，哈希 888fcd4c44de41c4）。完形相关登记：12-28 08:41 用户决定第 1、3、5 项；12-28 16:01 第 (1) 条（口径 (c)）；12-28 20:10 那条末尾的“近似持平”默认线；12-31 08:15 决定。旧红队意见 agents/redteam/rt_data_eval.md、agents/redteam/rt_osr_code_1600.md 第 E 节。
- 部署代码 v3.1 在容器 /home/claude/lm05b_v31/。实例上 transformers 5.27.1（envs/lm05b）、lm-eval 0.4.13（envs/lm05b_eval，通过 lm05b_env.pth 用训练 venv 的包）、fla 0.6.2、triton 3.5.0（/root/miniconda3/lib/python3.12/site-packages/triton，knobs.py 第 470 行有 TRITON_F32_DEFAULT）、kernels 0.19.3。hub_kernels.py 第 591–681 行是回退装饰器：导入 fla 成功时 CUDA 输入走 fla，CPU 输入走 torch 参考实现；USE_HUB_KERNELS 只管 hub 内核。
- 实例已有：exports/dd300m_step45787（DataDecide-300M 最终版的原生 Llama 转换）、exports/dd530m_step32500（09:06 开始转换，可能已完成，日志 exports/dd530m_step32500.conv.log）。

## 要审的文件（容器 /home/claude/sync/s0900/）
1. modeling_lm05b_floor.py v2：包住两个 GDN 内核入口；新增按设备计数、截断元素计数（设备上累加）、首次调用和退出时往 stderr 打证据行；导入时设 cudnn.allow_tf32=False。
2. export_floor_0900.py：钉住 v2 的哈希；加剩余空间检查、只许写到 exports/ 下、失败时删自己的 .tmp。
3. verify_export_0900.py：用 lm-eval 的 HFLM 按 CLI 的参数在 cuda:0 加载，另在 CPU 上同参数加载一份；通过条件写在文件开头。
4. run_cloze_0900.sh：CLI 包装，加 use_kernels=False、use_cache=False、max_length=2048、可选 tokenizer、USE_HUB_KERNELS=NO、TRITON_F32_DEFAULT=ieee、python -I、空工作目录、输出齐全检查、导出的证据行检查、剩余空间、进程表读不到就拒绝。
5. precheck_0900.py：CPU 上按 CLI 参数构造 HFLM，不跑任务，记分词和模型设置。
6. smoke_0900.py：batch 1 对 32 的逐题比较。
7. bootstrap_0900.py：判据计算（容器里用假数据测过拒绝路径和可重复性，见 /tmp/bt 不一定还在）。
8. check_0900_contam.py：13-gram 污染检查，借用实例上已审的 agents/eval_dedup_en.py（0b0997c0cbaf23e0）的 ngram_hashes 和 member。
9. dec_0930_draft.md：准备写进 decisions.md 的两条（上一轮复审的记录和新的登记）。脚本哈希占位符会在复审后填。

## 你要做的
1. 只读：可以用不走缓存的 contents API GET 读实例文件（不写实例文件、不用终端、不调用 sh2、put 或 getn、不起进程、不碰 GPU；浏览器全局变量一律用 rt0930_ 前缀；JT 是已开的 JupyterLab 标签页，不要改它）。记下第一个和最后一个 GET 的时间（以响应头 Date 为准）。可以在容器里读文件、跑 bash -n、py_compile 或纯 Python 的小测试（容器里没有 torch、transformers、lm-eval）。
2. 重点：(a) 上一轮的阻断 1 和重要 1–6、次要 1–10 是否真的解决，有没有改出新问题；(b) verify 与 CLI 的加载路径是否真的一致（HFLM 参数、环境变量、设备、dtype、use_cache），通过条件能否在 CLI 路径有问题时仍然通过；(c) run 脚本的证据行正则和 modeling 打印格式是否对得上（floor 打印成什么、device 字段）、atexit 里读 CUDA 张量是否可靠、采样子进程、退出码；(d) lm-eval 0.4.13 的 samples 和 results 文件格式（doc_hash、逐题 acc/acc_norm 字段、resps 结构、arguments 结构、n-shot、config.limit、n-samples）与 smoke、bootstrap、contam 的解析是否一致，请对照实例上 lm_eval 的源码（evaluator.py、evaluation_tracker.py、api/task.py 等）；(e) TRITON_F32_DEFAULT=ieee 在 triton 3.5.0 和 fla 0.6.2 下是否生效、会不会编译失败或改变结果之外的东西；cudnn.allow_tf32=False 放在 modeling 文件里是否合适；(f) 污染检查的定义和实现（数据源列表、uint16、分片、块重叠、位图、内存和时间）；(g) 登记草稿与旧登记和脚本是否一致，有没有可被事后操纵的地方；(h) 磁盘和顺序。
3. 记录：读实例的起止时间、逐条发现（阻断 / 重要 / 次要，证据和建议）、总结。最多 30 次浏览器调用，尽量 20 分钟内做完。
4. 回给主智能体：阻断、重要、次要各几条，每条一句话。
