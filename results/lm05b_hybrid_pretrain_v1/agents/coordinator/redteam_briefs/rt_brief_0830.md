你是独立红队复审员，审 lm05b 项目 2026-12-31 上午为完形评测新写的脚本和登记方案，在它们上实例运行之前。你没参与编写。记录用中文写到 /home/claude/sync/s0830/rt_check_0830.md。

## 背景
- 约 0.5B 的混合结构模型（Qwen3.5 结构：GGGA×6，18 层 Gated DeltaNet + 6 层门控注意力），在 AutoDL 2×A800 上训完：阶段 1 到第 22889 步，退火到第 28612 步（约 300 亿 token），12-31 03:29 结束。GPU 现在空着。
- 用户 12-31 08:23：“补充完善实验报告，需要使用gpu的实验继续进行”。
- 规则依据：容器 /home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/decisions.md（实例同名文件哈希 888fcd4c44de41c4）。和完形有关的登记：12-28 08:41 用户决定（第 1 项：所有模型用同一套官方 lm-eval CLI 和设置；第 3 项：导出带 −20 下限，改过的 HF 建模代码，用真实序列的 NLL 核对；第 5 项：英文去副本子集、近似重复和完形污染检查）；12-28 16:01 用户决定第 (1) 条（口径 (c)：8 项英文完形同算力近似持平，参照约 30B token；我们的 22889、退火终点和各臂都要跑）；12-28 20:10 那条里待定的“近似持平”默认线；12-31 08:15 决定；旧红队意见 agents/redteam/rt_data_eval.md 第 8 条附近（结论要在包装器和官方 CLI 两条路径下都成立）、agents/redteam/rt_osr_code_1600.md 第 E 节（batch 不变性冒烟测试、统一 dtype、use_cache=False 等）。
- 部署在实例上的代码（v3.1）在容器 /home/claude/lm05b_v31/；GDN 前向在 lm05b/model/gdn.py（g 先乘再 clamp 到 −gdn_g_floor，A 截到 gdn_a_max），导出在 lm05b/tools/export_hf.py。
- 实例上 transformers 5.27.1 的 Qwen3.5 代码：autodl-tmp/envs/lm05b/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py（第 651 行算 g，第 654、682、702 行按模块里的名字调用 torch_recurrent_gated_delta_rule / torch_chunk_gated_delta_rule，关键字 g=；类上有 @use_kernel_forward_from_hub 和 @use_kernelized_func 装饰器，这两个函数自己也有 @use_kernel_func_from_hub_with_fallback(..., "fla")）；lm-eval 0.4.13：autodl-tmp/envs/lm05b_eval/lib/python3.12/site-packages/lm_eval/models/huggingface.py；装饰器在 autodl-tmp/envs/lm05b/lib/python3.12/site-packages/transformers/integrations/hub_kernels.py（如果在别处，自己找）。fla 0.6.2 装在训练 venv，评测 venv 通过 .pth 能看到它。

## 要审的文件（容器 /home/claude/sync/s0830/）
1. modeling_lm05b_floor.py：导出文件夹里的自定义代码，包住两个 GDN 内核入口，调用前把 g clamp 到 −floor。
2. export_floor_0830.py：用部署树的 to_hf_model 导出 fp32，写 auto_map、lm05b_g_floor 和 lm05b_export.json。
3. verify_export_0830.py：在真实序列上对照原生模型（CPU fp32，sdpa + torch GDN），含无分隔符的版本、关掉下限的对照、GPU 路径、右填充批次、分词往返；登记的通过条件写在文件开头。
4. run_cloze_0830.sh：官方 lm-eval CLI 的运行包装（fp32、trust_remote_code=True、0-shot、batch 32、--log_samples、离线）。
5. items_0830.py：从 lm-eval 的 samples 文件取逐题对错（用于配对 bootstrap），以及批次不变性比较。
另外：DataDecide 参照要用已审过的 agents/check_1415_ddconv.py（30e958f3d135fe78）加 --save 转成原生 Llama 文件夹再跑 CLI；Pythia 原生 GPTNeoX 直接跑。

## 计划（主智能体打算在第一个完形结果出来前登记，请挑战）
- 主路径：上面的 CLI 设置，9 个任务（lambada_openai、piqa、hellaswag、winogrande、arc_easy、arc_challenge、social_iqa、boolq 进 8 项均值，GDN 论文的口径：hellaswag、arc_challenge 用 acc_norm，其余 acc；openbookqa 只报告）。
- 模型：我们的 28612（判据）、22889、avg_last4、A/B/A_rep 三臂（描述）；参照 DataDecide-300M 最终版 step45787（判据参照）、DataDecide-530M step32500（同 token，描述）和 step57776（上界，描述）、Pythia-410M step14000（同 token，下限）和 step143000（描述）；open-sci-ref 0.4B iter8000 两个（描述，只在 transformers 4.49 叠加环境能原样跑 lm-eval 时才跑）。顺序：冒烟测试 → 28612 和 DataDecide-300M → 稳健性路径 → 其余。
- 判据（12-28 20:10 的默认线，用户要求继续 GPU 实验、没有改线，所以按默认登记；在 28612 第一个完整完形结果出来前用户仍可改，之后改就标为事后）：28612 的 8 项均值减 DataDecide-300M 的；点估计 ≥ 0 为持平；≥ −1.0 分且逐题配对 bootstrap（每个任务内按题重抽，两个模型同一组题，10,000 次，种子 0，8 个任务等权）的 2.5% 分位 ≥ −2.0 分为近似持平；否则不算近似持平。
- 稳健性路径：项目自己的包装器 lm05b.eval.lm_eval_wrapper（804d5da4d6a22ec5，每个请求前加文本结束符；我们的模型用原生检查点 bf16 autocast，HF 模型用保存时的 dtype）跑 28612 和 DataDecide-300M；两条路径结论不一致就写“不稳健”。
- 冒烟测试：28612 的导出和 DataDecide-300M 各跑 arc_easy、lambada_openai，--limit 200，batch 1 对 batch 32，逐题比 loglik。
- 磁盘：数据盘约 10.7 GB 空闲；28612 的导出（2.1 GB）和 DataDecide-300M 的转换（1.5 GB）留到最后，其余导出和转换（各 2.1–2.4 GB）跑完一个删一个（只删自己这次建的）。

## 你要做的
1. 只读：可以用不走缓存的 contents API GET 读实例文件（不写实例文件、不用终端、不调用 sh2 或 put、不起进程、不碰 GPU；自己的浏览器全局变量一律用 rt0830_ 前缀；JT 是已开的 JupyterLab 标签页，不要改它）。记下第一个和最后一个 GET 的时间。可以在容器里读文件、跑 bash -n 或纯 Python 的小测试（不需要 GPU 和 transformers 的测试除外，容器里没有它们）。
2. 重点：(a) 包住模块级名字这个办法在 GPU 上、在类装饰器和 hub/fla 回退下是否一定生效；有没有别的路径算 g 或调内核而不经过这两个名字；(b) verify 的通过条件够不够、能不能漏掉错误（比如 GPU 上用的内核和 CPU 不同、use_cache、注意力实现）；(c) lm-eval 设置对各模型是否公平、一致（dtype、batch、前缀/BOS、max_length、trust_remote_code、tokenizer 的 pad 和特殊符号）；有没有更该先测的东西；(d) 各脚本的守卫、覆盖文件、失败判定；(e) 判据和 bootstrap 的写法是否清楚、是否可能被事后操纵；(f) decisions.md 里有没有登记过、这里漏掉的完形相关事项；(g) 磁盘计划。
3. 记录：读实例的起止时间、逐条发现（阻断 / 重要 / 次要，证据和建议）、总结。最多 30 次浏览器调用，尽量 15 分钟内做完。
4. 回给主智能体：阻断、重要、次要各几条，每条一句话。
