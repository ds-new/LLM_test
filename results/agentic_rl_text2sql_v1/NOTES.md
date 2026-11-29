# arl_analysis NOTES（被打断后以此为准）

## 约束
- 只读 ckpt/、sqlrl/；只写机器 /root/autodl-tmp/arl/analysis/；不用显卡；CPU：taskset -c 22-25 + nice；不停任何进程。
- 浏览器 JS 全局（前缀 __an）：__anTab、__anRun(cmd)、__anSh(cmd)（去横幅）、__anPut(rel,text)、__anGet(rel)。tab.page.evaluate（不是 tab.evaluate）。服务重启后这些全局可能丢失，需重新定义。

## 架构（数据只能经浏览器→我的上下文→云端）
- 机器 `analysis/machine/extract.py`：日志（6 类行：rollout perf / trainer perf / troll / step / sqlrl / eval）+ trace + gpumem → out/steps_<G>.csv、eval_<G>.csv、select_<G>.json、runinfo.json；有 eval/final 时 → final_models/acc/pairs/behaviour/pair_behaviour.csv（复用 evalkit compare.py）。
- 机器 `analysis/machine/bundle.py`：精简列 + tar.xz + base64，6000 字符一块，INDEX.txt 带每块 md5。
- 云端：incoming/ 放 INDEX.txt + c<i>.b64 → `unpack.py`（逐块 md5 校验）→ data/ → `plots.py` → figs/ → `report.py` → tables/ + RESULTS.md。`run_all.sh` 串起来。
- base64 经上下文转抄实测 3/3 块 md5 一致。

## 进度
- 20:4x 读完全部背景文件。
- [x] extract.py 云端合成数据测试通过；上传机器（md5 9641576…）；A 组跑通 0.7 s（108 步）。eval 数值与 BRIEF 巡检记录逐一一致（val 0.417…0.845，dev 0.413…0.824；第 100 步 val 0.852 dev 0.810）。暂定选检查点 iter_0000089（候选未齐）。
- [x] 用评估智能体 e2e 产物（state/eval/e2e/out）测试 final_stats 读取：通过（48 行 acc，行为 339 行）。合成数据测 pairs/Holm：通过。
- [x] 云端 extract.py 改了 base 角色优先取名为 base 的模型（md5 ae95feb9…）——**机器上仍是旧版 9641576…，需重传**。
- [x] bundle.py 上传机器（md5 30cd7235…），A 组 bundle 3 块拉回、unpack 成功（data/ 为 A 第 1–108 步）。
- [x] plots.py / common.py：图 1–6、10–12 用 A 组数据出图（figs/），7–9 无事后评测时跳过。
- [x] report.py 写完（20:47），**未运行过**。
- [ ] 跑 report.py；写 run_all.sh、机器端 extract_all.sh；重传 extract.py；用最新 A 数据再拉一次。

## A 组初步观察（数据：steps_A/eval_A，第 1–108 步）
- 学会提交：采样提交率第 3 步 ≥0.90、第 5 步 ≥0.95、第 6 步 ≥0.99；1–5 步提交后答对率 0.83（与基线"提交了的约 0.81"一致）→ 早期提升主要来自学会提交。
- 轮数：1–10 步 2.12–2.15 → 21–30 步 2.40 → 51–60 步 2.77（峰值）→ 81–90 步 2.50 → 101–108 步 2.71；不是单调上涨。几乎所有轮数增长来自提交前多执行（exec_sub ≈ 轮数−1）。71–90 步 1 轮（直接提交、不执行）比例升到 4–8.5%，之后回落到约 1%。
- val/dev 差：第 20 步后 val 比 dev 高 1–4 pp（第 100 步 0.852 vs 0.810）；第 10 步 dev 略高。
- 常量提交：108 步共 71 条（0.26%），30 条判对，多为把 execute 看到的结果抄成常量（`SELECT 0 AS count`）。
- 每步：step_time 中位约 100–120 s（随轮数涨）；训练 token 48 万→最高 81 万；显存峰值（3 s 采样）≤82.9 GB。
- [x] 20:5x 恢复后：report.py 跑通（A 组）；common/report 加环境变量覆盖（ARL_AN_DATA/FIGS/TABLES/RESULTS）供测试；合成三组+事后评测数据（/tmp/antest/cloud）跑通图 1–12 与 RESULTS 第 4–6 节；修 fig1 标签重叠、fig9 空面板、MDE 列符号、第 7 节墙钟算法。
- [x] run_all.sh（md5 9fbd5888…）、machine/extract_all.sh（6067240a…，后台运行 + out/STATUS）、PULL.md 写好；云端 run_all.sh 用 A 数据跑通。
- [x] 机器：extract.py 已打补丁到 ae95feb9（与云端一致），extract_all.sh 已上传并实跑（20:48，A 第 1–111 步，0 s，bundle 3 块）。云端 data/ 仍是 20:40 的 108 步版本（拉取通路已验证，未重复拉）。
- 机器上我的文件：analysis/machine/{extract.py,bundle.py,extract_all.sh,const_peek.py,patch1.py}、analysis/out/、analysis/test_e2e/。
- 状态：A 组数据阶段任务完成，待命。三组齐 + 事后评测完成后：extract_all.sh → 拉 bundle → run_all.sh。
- [x] 20:5x D14 改动：plots（横轴 k=s−1、口径图注、fig4 第三子图改一轮直接提交、supp1/supp2 图）、report（口径句、k、7b 时间线表、§11 补充分析 a–f）、machine/supplement.py（近似难度/按库/重复执行/常量提交/逐题对齐）、patch2（tr_direct_submit、日志首末时间、检查点列表）。机器与云端 md5 一致：extract c59429a0、bundle edff73b6、supplement 389e5901、extract_all 371c322f。20:53 机器重抽（A 第 1–113 步左右，3 块），待拉回。
- [x] 20:58 D14 全部完成：新 bundle（A 第 1–114 步，3 块 md5 全对）拉回，run_all.sh 跑通；图 1/2/4/supp1 目检无误（横轴 k、口径图注、fig4 新第三子图）。RESULTS 新增 7b 时间线表、§11 补充分析（a 训练-评测差距、b 常量提交已有；c–f 待事后评测）。待命。
- A 组补充观察：一轮直接提交（不执行）占比 k≈65–95 升到约 8%（单步最高约 17%），k≈100 后回落到 <1%；同期提交前执行次数下降。k=110 val 0.852。

## 11-27 16:2x 新任务（决策智能体）
- 任务一：三组训练数据抽取 → 拉回 → 图 1–6 与训练期表；事后评测部分等通知。
- 任务二：WHY_PROCESS_REWARD.md（H1–H6 + 文献 + 改法清单），图 figs/why_*.png。三档结论。
- 约束：机器只 CPU ≤4、只读、只写 analysis/；不碰显卡（评估智能体在用）。
- [x] 16:4x machine/why.py 写好（H1/H3/H2/H4 的 trace 统计：组构成与 ΣA² 占比、各轮优势、Φ=1 后提交/继续执行的加权优势差、组内相关、错误构成、按轮数答对率），合成数据测通；extract_all.sh 加 why 步骤和 SKIP_FINAL=1。
- slime 损失归一（读码，行号）：batch_builder.py:316-321（rollout_mask_sums=同一轨迹所有片段 loss_mask 之和）→ cp_utils.py:54/83（每样本 (x·mask).sum()/denom）→ loss.py:1529-1536 用 rollout_mask_sums 作分母 → loss.py:1565-1571（未开 calculate_per_token_loss 时 ÷ step_global_batch_size）。即：每条轨迹总权重相同，轨迹内每个生成 token 权重 1/L_traj。
- [x] 16:25 机器端三组训练抽取完成（SKIP_FINAL=1，5 s）：A/B/C 各 150 步、16 次评测；选点 A it149、B it59、C it119（与 BRIEF 一致）。bundle.py 精简（3 位有效数字、去掉不用的列，md5 cb8284c9），bundle 11 块（INDEX 已写到 incoming/）。正在逐块拉回（已拉的块在 incoming/c<i>.b64，md5 见 INDEX）。
- 已拉 c0–c4（md5 全对）
- 已拉 c0–c7
- 16:5x 11 块全部拉回并解包成功（data/ 为三组训练期数据 + why_*）
- 17:0x 任务一完成：图 1–6、10–12、supp1 三组同图已出；RESULTS 训练期部分（§2/3/7/7b/8）已更新。下一步：WHY 分析。
- 17:1x WHY 关键数字（训练 trace/日志，已核）：
  - H1：全对题组占比 A 0.56(k0-10)→0.74(30-50)→0.81(100-150)；B 相近；C 0.61–0.78。全对题组贡献的 ΣA² 占比：A 0，B 1–4%，C 32–56%。
  - H3（C）：Φ=1 之后各轮平均优势 −0.35~−0.39，为负比例 95–99%；提交轮 −0.20~−0.33。Φ=1 后"提交"与"继续执行"的 A/K（每 token 权重近似）：k=20–45 提交 −0.15~−0.16、执行 −0.10~−0.11，差 +0.04~+0.06（继续执行被罚得轻）；k≥55 两者都 ≈−0.06、差≈0。A 组同口径差为负（−0.01~−0.035）。Φ=1 后执行次数（每 5 步）C：63(k20)→245(k40)→375(k45)→832(k50)→1800(k55)。
  - H2（B）：全对题组内 score 差异由轮数解释的 R² 0.44–0.82；答对轨迹的 score 随轮数递增（k145：4轮1.26/5轮1.32/6轮1.39）。
  - H4：B k=90 未提交且用满 6 轮 10.3%（6 轮轨迹占 37%）；C k=60 4.6%（6 轮 70%）、invalid_call k70 3.75%、截断 k80 2.7%；之后 6 轮轨迹在最后一轮提交率→0.99。饱和前按轮数分层：2 轮答对 0.91–0.95、6 轮 0.39–0.55（混杂难度）；饱和后全 6 轮答对 0.86–0.89。
  - H5：val–dev 相关（k≥20，14 点）A 0.57 B 0.47 C 0.91；参数自举选点：A 选 150 概率 0.51、B 选 60 概率 0.52、C 选 120 概率 0.75；E[dev|所选] A 0.831±0.014 B 0.815±0.020 C 0.821±0.011。
  - H6：训练 token 总量 A 104M、B 207M、C 269M；墙钟 A 279 min、B 461、C 623；A 用完的墙钟，B 只到 k≈110、C 到 k≈89；同 104M token，B 到 k≈102、C 到 k≈82。
- 17:3x WHY_PROCESS_REWARD.md 写完（训练期部分），图 figs/why_h{1..6}*.png，数字 tables/why_numbers.json；已核对文中数字与 data/why_*.csv 一致。
- 17:3x WHY_PROCESS_REWARD.md 写完（训练期部分），图 figs/why_h{1..6}*.png，数字 tables/why_numbers.json；已核对文中数字与 data/why_*.csv 一致。
- 17:4x RESULTS.md 加 §13 引用 WHY；run_all.sh 加 why_plots 步骤（md5 见文件）。任务一与任务二训练期部分完成，待命等事后评测通知。
- 事后评测到后：机器 `bash analysis/machine/extract_all.sh`（不加 SKIP_FINAL）→ 拉 bundle（预计 15–18 块）→ `bash run_all.sh`；再把 WHY 的 H2 重复执行（supp_repeat.csv）、H4 C149 回落（C149 dev 轨迹）、H5 用串行重判数字补上。

## 11-27 18:0x 收尾任务（事后评测完成）
- 一、机器取数：touch HOLD → extract_all.sh（含 final）→ 拉回校验；另需逐题精简版 + dev 上 A149/B59/C119/B149/C149 各 30 条同题完整轨迹。完成后立刻报"数据已全部拉回"。
- 二、run_all 出图 7–9/主表/配对/行为；与 eval/final/report/report.json 核对。
- 三、补 WHY：重复执行（并入 H2/H3）、C150 回落拆解（配对 C119）、H5 串行重判重算、新小节 A vs B/C 的 test 差距逐题拆解。
- 四、交付：图清单、主表、一页结论要点草稿。
- 18:07 机器：HOLD 已 touch；上传 items.py(aa421250)/bundle.py(ec0bfbaf,BUNDLE_ONLY)/extract_all.sh(4a9b2b6f)；旧 out 改名 out_train_1625；extract_all 全量运行中（BUNDLE_ONLY 只打包新文件）。
- 18:10 机器 extract 完成（168 s）；evalcmp.py：我们的 final_acc/final_pairs 与评估智能体 report.json 的 86 项（主表+配对）逐项一致，最大差 5e-6（舍入）。bundle 2（只含新文件、去掉 report.json 全文，保留 compact 版）18 块，INDEX 已写到 incoming/；训练期旧块移到 incoming_train/。正在拉块。
- final bundle: c0–c5 已拉
- 18:25 final bundle 18/18 拉回并解包, md5 全过; 已通知协调者'数据已全部拉回'. 下一步: why_final.py, run_all.sh
- 18:26 run_all ok (figs7-9, main/pairs tables, RESULTS §4 加 report.json 核对 86 项). 下一步 WHY H7-H9
- 18:27 fig8 改为组间差(pp)+@150补充
- 18:29 WHY: H2 重复, H3 C重复, H4 C150 拆分 完成
- 18:30 WHY: H5 重算, H7 新增, 结论汇总更新, 改法#9
- 18:31 CONCLUSIONS_DRAFT.md 写完（主表、结论、WHY 摘要、局限、图表清单）. 全部任务完成
