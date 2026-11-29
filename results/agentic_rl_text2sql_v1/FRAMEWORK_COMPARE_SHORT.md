## 附：slime 与 verl 对比（精简版）

**说明**：只有 slime 在本机（2×RTX PRO 6000）上实测过；verl 的判断来自它 2026-11-26 的代码（commit 64aef647）和文档，**不是实测对比**。slime 版本为 79aa41a8（2026-11-06，即当日 main 最新）。完整版见 `FRAMEWORK_COMPARE.md`。

| 维度 | slime | verl |
|---|---|---|
| 定位 | 清华/智谱，SGLang 原生，代码小而直；README 称是 GLM-4.5 到 GLM-5.3 的 RL 框架 | 字节 Seed 发起、社区维护，HybridFlow 实现，功能大而全 |
| 训练后端 | 只有 Megatron；无 LoRA | FSDP/FSDP2/Megatron 等；有 LoRA |
| 推理后端 | SGLang（打补丁） | vLLM、SGLang、TRT-LLM |
| 异步 | 同步共卡；全异步要求训推分卡 | sync / colocate_async / separate_async |
| 算法 | GRPO、GSPO、CISPO、REINFORCE++、PPO、DAPO 部件、TIS | 以上全部，另有 RLOO、ReMax、OTB、rollout correction 等更多选择 |
| 多轮工具 | 一个自定义 async 生成函数，自己管 token 和 loss_mask | AgentLoop + 工具注册 + 分词一致性检查 |
| 按轮信用分配 | 不改源码已实现（每轮拆成一个样本 + 奖励后处理钩子）；训练 token 约 ×2【实测】 | 逐 token 奖励张量 + 可注册优势函数，表达更自然；但需改约 10 行加写约 30 行【读代码，未运行】 |
| 可观测性 | tensorboard/wandb，轨迹落盘要自己写 | 多种 logger、按步 jsonl、trace，开箱更全 |
| 安装 | 推荐 docker；非 docker 在 sm_120 上踩了 6 个坑，有卡阶段约 31 分钟【实测】 | uv 锁文件 + 预编译轮子；sm_120 适配【未核实】 |
| 社区（11-26） | 约 8.4k star；近 3 月 50 个提交 | 约 23.9k star；近 3 月 337 个提交；PyPI 0.9.1 |

**slime 实测数字**（Qwen3-4B，2 卡）：SFT 约 1.07 万 token/s、每卡约 54 GB；RL 训练端约 1.4 万 token/s，SQL 任务 73–119 s/步，显存峰值 82–84 GB；colocate 切换加权重同步约 12–18 s/步；ReTool RL 250–300 s/步（生成长尾）。

**slime 实测踩到的坑**：样例脚本含 `pkill -9 python` / `ray stop --force`（会杀掉 JupyterLab）；sm_120 上 `--attention-backend flash` 不可用；`--save-debug-rollout-data` 与只存模型冲突；ReTool 样例套了两层聊天模板。

**建议**：本项目继续用 slime（已装通，按轮方案做过数值核对）；想学 Megatron、为预训练打基础，slime 更贴近；想用 LoRA、vLLM、快速试多种算法、要更全的可观测性，选 verl。下一步：用 verl 以 FSDP2 复现同一个 SQL 任务的 A 组和 C 组，把本对比变成实测。

**不确定之处**：verl 的性能、sm_120 可用性和按轮方案都没有运行验证；公开资料里没有两者同任务同硬件的对比。
