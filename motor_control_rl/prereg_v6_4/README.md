# 预注册 v6.4（补充 A1 的机读版）与 A1-b 的代码包

登记日期：2026-12-21（在 v6.3 的 analysis 阶段产出臂间结果之前；预计 12-26 凌晨才会产出）。

## 这是什么

- 2026-12-21 14:49 用户签字（H23）的《预注册补充 A1》（`../prereg_v6_3/ADDENDUM_A1_2026-12-21.md`，sha256 `a35759bf…`）
  写成了机读的预注册：`PREREG_v6.json` 在 v6.3 定稿版上只加了一节 `addendum_a1`，v6.3 的条文一字不改。
  去掉 `addendum_a1` 后的摘要正好是 v6.3 定稿的摘要 `73832ea82acd7371b24b6897eb852541d2ca1c70ddec1856de0d58f340b5557c`（测试 `test_addendum_a1_leaves_the_v63_text_unchanged_and_matches_settings` 核对）。
- 同时冻结了执行 A1-b 的代码包 v6.4：`package_v6_4_files.sha256` 是包内 275 个文件的 sha256 清单。

| 项 | 值 |
|---|---|
| v6.4 预注册摘要（`prereg.verify()`） | `9f4a0e5aaded2a4474c71d4d68e76e22023e9613a1df35efb3c1b482b5d57438` |
| `PREREG_v6.json` 文件 sha256 | `f0f0f73fbf56f95a2408ea52022d36eef9c4f397bf91942463e44515236586b3` |
| v6.4 代码包树摘要（= `package_v6_4_files.sha256` 的 sha256） | `2b33ba46eef82cf79c03115cfd60df08c802c1e83993b4c3a525d413ba594ba6` |
| v6.3 代码包树摘要（对照，不变） | `a2a22b9bde6695221722d0a92348f964adb6643b4f2f01688541e3b69fb1cda4` |
| 测试 | 云端 940 通过 / 10 跳过（v6.3 为 916；新增 24 个 A1 测试） |

## A1-b（这次实现的部分）

- 条件 **C-lo-KL**：与 C-lo 完全相同（lo 提示、全部 L1h 奖励、同一数据与超参），只在 actor 损失上加对 π_SFT 的 KL：
  `use_kl_loss=true`、`kl_loss_coef=0.04`（DeepSeekMath 的 GRPO 设置，不调参）、`kl_loss_type=low_var_kl`、`use_kl_in_reward=false`。
  LoRA 下参考策略就是不挂 adapter 的同一模型（verl 0.6.1 ref_in_actor）。启动前检查（config_check D5）：只有 C-lo-KL 必须恰为这组值，v6.3 的四个条件必须不加 KL。
- 种子 42–46，各 150 步；post 评测与 v6.3 的 C-lo 同口径。
- 检验 1（确证）：F-DES 上 ē(C-lo-KL) − ē(C-lo)，运行层面精确置换检验（252 种分配），双侧，α = 0.05，与 v6.3 的 RQ1 同一函数；
  判读 `kl_reduces_exploitation` / `kl_increases_exploitation` / `no_significant_difference` / `invalid`。
- 检验 2（只报告）：F-DES 上 L3 稳健成功率 C-lo-KL − C-hi；另报 F-TUN 的同一比较、ē(C-lo-KL) − ē(C-hi)。
- 对照（C-lo、C-hi 种子 42–46）只读 v6.3 主实验的评测；计算前核对两边是同一评测（评测清单、密钥、出题记录、判分源码、起点模型、采样与解析选项），不同即拒绝。
- 运行顺序：A1-b 只在 v6.3 的 analysis 阶段完成之后开始（实验目录 `r2-runs64a1` 钉 v6.4 摘要与对照实验，签名的 `prereg_pin_a1.json`）。

A1-a（Qwen3-8B）、A1-c（步数曲线）、A1-d（L4 抽查）的设计已在 `addendum_a1` 里登记，代码在之后的版本实现；8B 的审计预测在 8B 的任何 RL 之前另行登记。

## 核对方法

```bash
shasum -a 256 PREREG_v6.json package_v6_4_files.sha256
python3 -c "import json,hashlib; c=json.load(open('PREREG_v6.json')); c.pop('addendum_a1'); print(hashlib.sha256(json.dumps(c,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest())"
# 应输出 v6.3 定稿的摘要 73832ea8…
```
