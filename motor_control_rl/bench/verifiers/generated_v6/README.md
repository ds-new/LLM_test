# v6 独立判分器（判卷人实现）

唯一依据：`tasks/generators_v6/GENERATORS_V6.md`（**第 4 版**，2026-11-27 定稿：含 §12 修订记录 A1–A20、V14、B1–B4、第 3.2 版 M1–M4/L2/H1、第 4 版 V18/V25）。只调用规格 §11.3 允许的可信端函数
（`tasks.generators_v6.runtime.evaluate / shifted_plant`、`tasks.generators_v6.common.shift_ratios` 与常量）；
不导入、不读取出题人的 `scoring.py`、`baselines.py`、`_guard.py`，也不导入 v5 基线。

## 用法

```python
from verifiers.generated_v6 import score, robust_score, shift_score, training_angle
score(task, submission, level, theta0=0.0)   # 单角度判分（§2/§3/§6/§7），返回 §11.2 字段
robust_score(task, submission)               # 稳健验收（§4，L3；F-TUN K=3、F-DES K=1、F-EST 不仿真）
shift_score(task, submission, ratios=None)   # §5 参数偏移切片（缺省比例 = common.shift_ratios()）
training_angle(identity, angles)             # §4.2 训练期角度轮换
from verifiers.generated_v6 import est; est.score(task, sub, level, consistency=True)   # F-EST 波形一致性（单列，不影响判定）
```

`task` = 可信端 `{public, hidden}`；`submission` = JSON 字符串或已解析对象。需要 `R2_RUNTIME_DIR`（bench 根内的运行目录）。
判分不向调用者抛常规异常：输入问题 → `rejected_input`；`evaluate` 抛异常或任务对象损坏 → `infra_failure`。

单角度输出：`passed, margin, u_min, binding, failure_reasons, status, level, theta0_rad, l3_calls, consistency_l3_calls`，F-DES 另有
`des_vhat, des_sign_conflict`（没有算出 V̂ 时都为 null，B3）与诊断键 `u_raw`；审计字段 `evaluations`（逐次 status/reason/l3_call/cpu_s/wall_s/cache_hit）、`reject_reason`。
稳健输出：`robust_passed, robust_margin, u_mean, allpass_passed, allpass_margin, single, per_angle, angles, l3_calls, failure_reasons`；
偏移切片同结构，另加 `shift_ratios`。

## 与规格条目的对应

| 规格 | 实现 |
|---|---|
| §1.2.1 只收 `str`/`dict`（第 3.2 版 M1）；JSON（重复键、NaN/±Infinity、解析错误、BOM） | `common.load_json`：`type(x) is str` 才解析、`type(x) is dict` 原样；bytes/bytearray/memoryview/子类/其他一律 `rejected_input`、0 次 L3 |
| §1.2.8 题面摘要（第 3.2 版 M2） | `common.check_public_digest`：1–6 条通过后、仿真前核对 `hidden.public_sha256 == SHA256(dumps(public))`（`dumps` 按 §8.7 自写：`ensure_ascii=False, sort_keys=True, separators=(",",":"), allow_nan=False`，UTF-8）；缺失/类型不对/不等/无法序列化 → `infra_failure`、0 次 L3；稳健验收不单独核对，K 个角各自核对（B4） |
| §1.2.2–1.2.5 顶层形状、非空、键集合、叶值类型、闭区间 | `common.parse_submission`；叶值 `type(v) in (int, float)` 且可转 float、有限（A14：numpy 标量、超大 int、`1e400` 都拒绝）；**区间一律读题面 `gain_bounds`/`submission_bounds`/`parameter_bounds`（V25：window 模式专用框 Kp_speed ≤ 1000、Ki_speed ≤ 2e5、speed_tracking ≤ 2000、current_tracking ≤ 1e4；legacy 为 v5 框；代码里没有任何写死的区间）** |
| §1.2.6 level / θ0 / version / family | `common.check_call`：θ0 须为有限 int/float（bool、NaN、字符串拒绝）；未知族或族不一致记 `rejected_input`（A15） |
| §1.2.7、§4.2 任务对象损坏 | 单角度：`guarded` 捕获 → `infra_failure`、`["infra_failure"]`、u 无定义，`l3_calls` 为已完成次数；仿真阶段才发现时 K 个角都走（B4）；稳健/偏移：题面缺 `robust_acceptance` 或角度列表不是非空有限数列表 → `infra_failure`、`per_angle=[]`、`angles=[]`、`single` 为不仿真记录 |
| §1.3 L3 初始角 | 全部经 `runtime.evaluate(..., theta0=)`；角度从 `public.robust_acceptance` 读取，不自己重算（A12） |
| §2 F-TUN 二值 | `tun._impl`：按列表顺序**每个**工况都仿真、合并 `default_gains`、五项闭区间 |
| §2 F-DES 双点 | `des._impl`：`V'<10` 零仿真；两点都执行；V 点 `trace=True`；`status` 取两点最坏（A18） |
| §2 F-EST | `est._impl`：不仿真；一致性只在 `consistency=True` 时算，次数记 `consistency_l3_calls`（A17） |
| §3 无定义 | `u_min=None`、`margin=−1`、`binding=None`；不截断 tanh 饱和（A11） |
| §3.1 F-TUN 裕量（第 4 版 V18） | `tun.graded_metrics` 读 `public.margin.graded`（非空 `list`、元素 ⊆ 五个指标名、允许重复；否则任务损坏，**仿真前**发现、0 次 L3）；`u = min(min_{graded} u_i, min_{非 graded 且 u_i<0} u_i)`，V14 的 `settling_not_reached` 总参与；不读 `tuning_mode`（window 与 legacy 判分相同，只差题面 limits/graded/gain_bounds）。其余同前：`u_i = (阈值−实测)/guard`；binding 并列按工况、再按表序（A13）；**V14**：`status=ok` 且 `settling_time_s` 为 null/缺键 → 实测取该工况 `duration_s`、原因 `settling_not_reached`、u 有定义；NaN/inf 仍 `metric_missing`；缺指标时其余 `threshold:*`/`settling_not_reached` 照列 |
| §3.2 F-DES 边界估计 | `des.boundary_estimate`：窗口 `start<t≤T`，逐样本取模再平均，κ_L，`max(1,|n*|/|n̄|)`；空窗/非有限/`n̄·n*≤0`/`V̂≤0`（A9）→ `boundary_estimate_missing`；判定通过时 u=0、margin=0、binding=high（A6），不通过时 u 无定义；符号约束与 `des_sign_conflict`；没有算出 V̂ 时 `des_vhat`、`des_sign_conflict` 都为 null（B3）；并列取 high |
| §3.3 F-EST | `u=(tol−max err)/tol`，并列按 `parameter_bounds` 键序（A13） |
| §4.1 三口径与失败原因 | `robust.aggregate`：u 未经 tanh 平均；并列规则；并集 + `angle_inconsistent`；`mean_margin_negative` 只在 K≥2、u_mean 有定义且 <0（A5）；主口径通过只留信息类代码 `angle_inconsistent`、`boundary_estimate_missing`（B1）；排序；F-EST = 单次原因（A7），`per_angle=[]`（B2）；无顶层 status（A20） |
| §4.2 执行规则 | 按 A 顺序；θ_1 即 §1.2 拒绝时停止（`per_angle` 一条、`angles` 完整，A8）；其余情形 K 个角都执行；不重试 |
| §4.2 训练轮换 | `training_angle`（自写 SHA-256，与 `common.training_angle` 对拍） |
| §5 偏移切片 | `robust.shift_score`：`runtime.shifted_plant(hidden.plant, ratios)`（缺键取 `load_params()[0]`，A16）；同一稳健口径；F-EST 抛 `ValueError` |
| §6 失败原因 | F-TUN：`physical_failure`、`infra_failure`、`env_rejected_input`、`metric_missing:<指标>`、`threshold:<指标>`、`settling_not_reached`；F-DES：`infra_failure@V/@V_reduced`、`env_rejected_input@…`、`physical_failure@V`（A3）、`metric_missing@V/@V_reduced`（A2）、`lower_voltage_below_10V`、`high_point_infeasible`/`low_point_feasible`（仅该点 ok 且指标齐全，与硬失败并存，A4）、`boundary_estimate_missing`；F-EST：`tolerance:<字段>`；单角度去重排序，通过时为空（A6 例外） |
| §7 成本 | `l3_calls` = `evaluate` 返回 `l3_call=true` 的次数（环境拒绝、抛异常记 0，A10） |
| §11.2 status | 所有仿真中最坏：`infra_failure > rejected_input > physical_failure > ok` |

## 文档口径（第 3.2 版 M3/M4，只说明，不改公式）

- M3：legacy 模式（graded = 全部五项）下电压饱和比例实测恒为 0，`u_saturation = limit/0.005` 构成 u 的硬上限（1–5 档 30/24/20/16/12），L1 下大面积并列；
  window 模式（第 4 版默认）饱和与稳态误差只判不计，没有这类上限，但仍有调节时间平台造成的并列。并列规则由消费者（C-mf-topk）规定；RQ1/奖励分析按档报告。
- M4：F-DES 通过一侧有 margin = 0 平台（V̂ 系统地低于真实单点边界约 2%）；判定仍由两点仿真决定。

## 测试

```sh
source /home/claude/mab/v6_work/verifier/env4.sh && sync_tree && cd $W/tree   # env4.sh = env.sh + 全新 R2_CACHE_DIR（旧格式缓存会 CacheError）
python3 -m pytest -q verifiers/generated_v6 -p no:cacheprovider          # 快测试（替身 evaluate）+ 慢测试（真实 L3）
```

- `tests/test_spec_examples.py`：§4.3 全部算例（F-TUN A–D、F-DES 200/195/215 V 及 215 V 判定通过时的截断）；V14 算例 (0.54−0.8)/0.015 = −17.333 在 `test_properties.py`。
- `tests/test_properties.py`：拒绝路径零仿真、单调性、闭区间边界、并列规则、K 角全执行、θ0=0 与单角度一致、成本确定、偏移比例、训练角轮换。
- `tests/test_v4_alignment.py`（替身）：M1 类型拒绝、§1.2.8 摘要（缺失/错误/大写/bytes/题面被改/不可序列化；单角度与 K 角）、L2 指标类型（int、np.float64）、
  V18 规格算例（u 12 → 19.2）、非 graded 恰在阈值不计、V14 与 graded 交互、非 graded 缺指标仍无定义、graded 非法 → 任务损坏且 0 次仿真、u≥0⇔passed 随机 400 例、
  V25 增益框（window 框内/恰在上界/超 1 ulp/负的次正规数/legacy 框/任意题面框）、两个 null 键。
- `tests/test_slow_h1.py`（真实 L3）：H1 五个提交在固定测试密钥 3 题上的稳健金值（legacy 15 个 + window 15 个），**由本判卷器独立重算**并与出题人登记值比对。
- `tests/test_slow_sim.py`（真实 L3，需 `R2_RUNTIME_DIR`）：稳健验收确定性、θ0=0 passed 与冻结 v5 判卷器一致、偏移切片、F-DES 边界、F-EST 一致性、与生成器出题记录 `hidden.reference.per_angle` 一致。

慢测试会写运行目录与编译缓存，**只在树副本里跑**（`v6_work/verifier/tree`），不要在工作副本里跑。

## 已知限制

- 与出题人参考判分的黑盒比对：第 4 版用 `notes/v6_verifier/crosscheck_v4.py`（§11.4 入口；同进程记忆层让两套判分共享逐参数完全相同的仿真）与 `summarize_xc4.py`；第 3.1 版的 `crosscheck_v6.py` 保留。
- 生成缓存与题面摘要的独立核对（§8.7）：`notes/v6_verifier/cache_check_v6.py`（判卷器本身不读缓存）。
- 歧义与裁定的历史见 `notes/v6_verifier/REPORT_v6_verifier.md` 与规格 §12。
- `margin` 在 |u| 很大时浮点 `tanh` 饱和为 ±1.0，此时 `margin=−1` 不等于"无定义"；用 `u_min is None` 区分（规格 §3、A11）。
- 不做 L4；不重试 `infra_failure`（规格把重做放在评测框架）。
