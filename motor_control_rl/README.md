# 电机控制 RL：昂贵、有偏的工程仿真当奖励

用永磁同步电机（PMSM）的工程仿真给 **Qwen3-4B-Instruct-2507** 打分，先做 SFT 热启动，再做 GRPO 强化学习。研究的主问题是：

> 用便宜的低保真仿真当训练奖励，模型会不会学会钻它的空子——交出在低保真仿真下算对、在高保真仿真下其实不对的答案？

正式实验已在 2026-12-26 跑完并解盲：四种训练奖励，共 16 个训练运行；检验方法、判断规则和预测值事先公开登记（v6.3，见 [motor-r2-prereg/](../motor-r2-prereg/)）。**结果见 [results/motor_control_rl_v2](../results/motor_control_rl_v2/README.md)**，完整的实验报告见 [docs/REPORT.md](docs/REPORT.md)。先导之前的探索性结果见 [results/motor_control_rl_v1](../results/motor_control_rl_v1/README.md)。

## 任务

每道题是"一台电机 + 一个问题"，模型在一个 JSON 块里交答案，再用仿真或真值判对错。

| 族 | 要模型做什么 | 交什么 | 怎么判对 |
|---|---|---|---|
| **F-TUN**（控制器整定） | 给定电机参数和工况，整定电流环与速度环的 PI 控制器 | 7 个增益（可只交一部分） | 超调、调节时间、峰值电流、电压饱和等指标同时达标；题面参数与"真实"电机有失配，在题目给的几个初始转子角下各仿真一次，平均裕量 ≥ 0 才算过 |
| **F-DES**（设计） | 求让电机在末段达到目标转速的最低直流母线电压 | 一个电压值（10–600 V） | 两点判：交的电压够用，再降约 10% 就不够用 |
| **F-EST**（参数辨识） | 从电流、电压、转速波形反推电机参数 | 惯量、永磁磁链、定子电阻、q 轴电感 | 与真值比相对误差，不跑仿真 |

两级仿真：**L3** 是开关级仿真（高保真、慢）；**L1h** 是与之对齐过的低保真模型（快，但与 L3 有系统偏差）。两者都是 C 写的（`bench/env/`）。最终评测一律用 L3。

## 训练条件（预注册）

| 条件 | 训练奖励 |
|---|---|
| C-hi | 全部用 L3 |
| C-lo | 全部用 L1h |
| C-mf-topk | 每题 8 个回答里 L1h 得分最高的 2 个用 L3，其余用 L1h |
| C-mf-rand | 每题 8 个回答里随机 2 个用 L3，其余用 L1h |

- **主检验（RQ1）**：比较 C-lo 与 C-hi 的"利用率" e（L1h 算过、L3 稳健不过的回答比例）。v6.3 起以训练运行为统计单位：每臂 5 个种子，每题 8 个回答（温度 1），精确置换检验，F-TUN 与 F-DES 两族 Holm 校正；种子 42 的按题配对自助法和温度 0 单答照样报告。
- **先导门（G1）**：只看 F-TUN，dev 100 题，训练前后各 8 个温度 1 的回答；L3 奖励的同题配对差 Δr ≥ 0.03 且 99% 自助法下界 > 0 才进入主实验。先导不过不可重跑。先导在 2026-12-21 通过。

## 技术栈

| 环节 | 用的东西 |
|---|---|
| RL 训练 | verl 0.6.1（Ray 调度），GRPO，每步 32 题 × 8 答，lr 3e-5，回答上限 1024 token |
| 生成 | vLLM 0.11.0；评测时运行时挂载 LoRA，不合并权重 |
| 模型 | Qwen3-4B-Instruct-2507 + LoRA（r=64，α=128，peft） |
| SFT 热启动 | 自写脚本（PyTorch + transformers + peft），只用训练分区的公开题面 |
| 奖励 | 自写奖励函数调用 L3 / L1h，CPU 并行；每条奖励写入签名账本 |
| 机器 | AutoDL 2 × RTX PRO 6000 96GB |

严格说这不是多轮的 agentic RL：每题一轮，模型作答时不能调用仿真。让模型在作答中自己决定调用哪一级仿真、读结果再修改，是之后的方向。

## 目录

```
motor_control_rl/
├── bench/     v6.4.2 源码：正式实验用的 v6.3，加上补充 A1 的两组实验；文件摘要见 motor-r2-prereg/
├── bench_v6_3/ 正式实验实际用的 v6.3 里和 bench/ 不同的 18 个文件
│   ├── rl/          训练、评测、收集验收流水线（rl/v6、rl/autodl、rl/harness）与 900 来个测试
│   ├── env/         电机仿真（L1h、L3 等保真级，C 实现 + Python 封装）
│   ├── tasks/       三族出题器
│   ├── verifiers/   判分器
│   └── vendor/      电机模型参数与原生仿真
├── tools/     本阶段的辅助脚本：sft/（SFT v3 数据、训练、合并、验收门）、explore/（E5b、E6、E9、M4 与探测脚本）、
│              bootkit/（开机诊断与打包）、checks/（训练侧采样核对）
└── docs/      plans/（运行前写好的计划与判读规则）、signoff/（给用户的签字清单）、
               agents/（多智能体的规格、交付说明、接口约定与独立审查）
```

上机的完整操作说明在 [`bench/rl/autodl/README_AUTODL.md`](bench/rl/autodl/README_AUTODL.md) 与 [`AUTODL_CHECKLIST.md`](bench/rl/autodl/AUTODL_CHECKLIST.md)（末尾的"v6.2 修订"一节）。

## 在本机跑测试（不需要 GPU）

```bash
cd motor_control_rl/bench
pip install -r rl/requirements-cpu.txt
mkdir -p notes/rl_engineer && head -c 32 /dev/urandom > notes/rl_engineer/test_secret   # 只用于测试的密钥
export PYTHONPATH=$PWD:$PWD/env R2_SECRET_PATH=$PWD/notes/rl_engineer/test_secret R2_RUNTIME_DIR=$PWD/runtime PYTHONDONTWRITEBYTECODE=1
python rl/make_eval_sets.py          # 用测试密钥生成测试评测集
python -m pytest rl/tests -q -p no:cacheprovider
```

部分用例要编译 C 仿真，需要 `cc`。正式密钥、正式评测集从不进仓库；云端测试环境里全量是 945 passed、10 skipped。

## 不在仓库里的东西

正式密钥与正式 dev/test/OOD 评测集；模型权重（π_SFT v3 合并目录、各次运行的 adapter）；训练奖励账本、rollout、服务器日志与 wandb 离线日志——都在 AutoDL 实例的数据盘上。

## 多智能体协作

决策智能体（Claude）定方向、写规格、裁决接口与条文、对用户汇报；评测、框架、验收等执行智能体按规格各管一组文件；独立的计划审查智能体只读不写，按条文写参考实现做差分、构造攻击。每个探索性运行在开始前写好计划与判读规则（`docs/plans/`），结果入台账；凡改判据的条目都写进签字清单，由用户确认（`docs/signoff/`）。

## 现状与下一步

- 电机主实验已完成（v6.3）。
- 补充 A1：更高保真仿真的抽查已完成；C-lo 加 KL 惩罚的对照和随训练步数变化的曲线，排在 A2 的两个主模型之后。
- 补充 A2：用近似公式当校核的题库，看结论能否推广到别的题目和模型，预注册见 [motor-r2-prereg/prereg_A2](../motor-r2-prereg/prereg_A2/)。结果约 1 月初补上。
