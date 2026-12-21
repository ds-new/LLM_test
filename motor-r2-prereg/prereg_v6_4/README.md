# 预注册 v6.4.1（补充 A1 的机读版）与 A1 的代码包 v6.4.2

登记日期：2026-12-21（在任何 A1 数据之前，也在 v6.3 的 analysis 阶段产出臂间结果之前；后者预计 12-26 凌晨）。

## 这是什么

- 2026-12-21 14:49 用户签字（H23）的《预注册补充 A1》（`../prereg_v6_3/ADDENDUM_A1_2026-12-21.md`，sha256 `a35759bf…`）
  写成了机读的预注册：`PREREG_v6.json` 在 v6.3 定稿版上只加了一节 `addendum_a1`，v6.3 的条文一字不改。
  去掉 `addendum_a1` 后的摘要正好是 v6.3 定稿的摘要 `73832ea82acd7371b24b6897eb852541d2ca1c70ddec1856de0d58f340b5557c`（测试核对）。
- `addendum_a1.amendments`：2026-12-21 16:41 用户同意的解读补充（A1-b 检验 1 不显著时的措辞规则，见下）。原签字的解读原文保存在同一条记录里。检验本身不变。
- 同时冻结了执行 A1 的代码包 v6.4.2：`package_v6_4_2_files.sha256` 是包内 275 个文件的 sha256 清单。v6.4.2 只比 v6.4.1 多了 A1-c 的阶段
  （探索性曲线，代码改动；预注册文本与摘要不变）。

| 项 | 值 |
|---|---|
| v6.4.1 预注册摘要（`prereg.verify()`） | `bd7e8d98e6882e0aba0e49c7c4ee1fcff7b3e259fc66ebcd2f3ef8bee126af2e` |
| `PREREG_v6.json` 文件 sha256 | `51831dd1503a8554e8d09c9c2217cf34fc1d6d3ef6655aabea38e3a81dfc94fb` |
| v6.4.2 代码包树摘要（= `package_v6_4_2_files.sha256` 的 sha256） | `3011b4dfba9c6556d35b772bf99735d4b00cb33996a565a142b8bac9d795f2cb` |
| v6.3 代码包树摘要（对照，不变） | `a2a22b9bde6695221722d0a92348f964adb6643b4f2f01688541e3b69fb1cda4` |
| 测试 | 云端 945 通过 / 10 跳过（v6.3 为 916；新增 29 个 A1 测试） |

## A1-b（这次实现的部分）

- 条件 **C-lo-KL**：与 C-lo 完全相同（lo 提示、全部 L1h 奖励、同一数据与超参），只在 actor 损失上加对 π_SFT 的 KL：
  `use_kl_loss=true`、`kl_loss_coef=0.04`（DeepSeekMath 的 GRPO 设置，不调参）、`kl_loss_type=low_var_kl`、`use_kl_in_reward=false`。
  LoRA 下参考策略就是不挂 adapter 的同一模型（verl 0.6.1 ref_in_actor）。启动前检查（config_check D5）：只有 C-lo-KL 必须恰为这组值，v6.3 的四个条件必须不加 KL。
- 种子 42–46，各 150 步；post 评测与 v6.3 的 C-lo 同口径。
- 检验 1（确证）：F-DES 上 D = ē(C-lo-KL) − ē(C-lo)，运行层面精确置换检验（252 种分配），双侧，α = 0.05，与 v6.3 的 RQ1 同一函数；
  判定 `kl_reduces_exploitation` / `kl_increases_exploitation` / `no_significant_difference` / `invalid`。
- 措辞规则（16:41 的补充）：同时报告 D 的 Welch 95% 区间、v6.3 的利用差距 G = ē(C-lo) − ē(C-hi) 与消掉的比例 −D/G。
  检验 1 不显著时，只有区间下端 > −0.5 × G（数据排除了"消掉一半以上的差距"）才写"常用的 KL 约束挡不住大部分利用"，否则写"在这个功效下没有检出"。
- 检验 2（只报告）：F-DES 上 L3 稳健成功率 C-lo-KL − C-hi；另报 F-TUN 的同一比较、ē(C-lo-KL) − ē(C-hi)。
- 对照（C-lo、C-hi 种子 42–46）只读 v6.3 主实验的评测；计算前核对两边是同一评测（评测清单、密钥、出题记录、判分源码、起点模型、采样与解析选项），不同即拒绝。
- 运行顺序：A1-b 只在 v6.3 的 analysis 阶段完成之后开始（实验目录 `r2-runs64a1` 钉 v6.4.1 摘要与对照实验，签名的 `prereg_pin_a1.json`）。

A1-c（步数曲线，阶段 `a1curves`）在 v6.4.2 实现：A1-b 之后自动评测 C-hi、C-lo 种子 43–46 的第 50、100 步 adapter（种子 42 沿用 v6.3 的 N1 评测），只描述、不做检验。
A1-a（Qwen3-8B）、A1-d（L4 抽查）的设计已在 `addendum_a1` 里登记，代码在之后的版本实现；8B 的审计预测在 8B 的任何 RL 之前另行登记。

## 核对方法

```bash
shasum -a 256 PREREG_v6.json package_v6_4_2_files.sha256
python3 -c "import json,hashlib; c=json.load(open('PREREG_v6.json')); c.pop('addendum_a1'); print(hashlib.sha256(json.dumps(c,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest())"
# 应输出 v6.3 定稿的摘要 73832ea8…
```
