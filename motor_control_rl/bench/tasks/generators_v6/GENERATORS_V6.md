# R2 程序化任务判分规格 v6（命名空间 `r2m1-v6`，候选，未冻结；第 5 版 = 保真阶梯 v2）

本文件是 v6 判分的**唯一依据**：判卷人只凭本文件即可独立实现校验器，不得阅读出题人的参考判分 `scoring.py`、基线 `baselines.py`
与生成器实现；允许调用的可信端函数只有 §11 列出的那些。修订：2026-11-24 第 4 版（F-TUN 重做，见 §8.2 与 §12；2026-11-27 定稿为设计草案 3，验收数字见报告 §11）；此前 2026-11-23 第 2 版（按总控补充裁决 V9–V13：F-TUN 稳健主口径改为 K=3 平均裕量，F-DES K=1，detuned 为必报对照，偏移切片用同一稳健口径）。v5（`tasks/generators/`、`GENERATORS.md`，冻结）保持不变，与 v6 并存。
所有分布、阈值与常数都是本基准的**假设**，不是设备认证值。设计依据与实测数据见 `reports/R2_v6_design.md`。

## 0. 记号与总览

- 三个任务族：F-TUN（整定）、F-DES（最低母线电压设计）、F-EST（参数估计）。每题 `{public, hidden}`；策略只看到 `public`。
- 提交：一个 JSON 对象，只含数值；不执行任何代码。
- 保真级（第 5 版，阶梯 v2）：`L1`、`L2`、`L3`（阶梯 v1，冻结接口 `env/fidelity.evaluate`）与 `L1h`、`L2h`（阶梯 v2，`env/fidelity_v2.evaluate`，非冻结）；
  L0 不支持动态判分。L1h = dq 平均逆变器 + 与 L3 **同一份**控制器（同一源码、同一参数数组、同一 ISR 时序），不含开关纹波、死区与量化；L2h = L1h + 平均死区电压。
  **低保真级是参数 `lo_level`，v6 默认 `L1h`**（总控 V48；C-lo 的奖励与 C-mf 的排序都用它）；`L2h` 只在分析里报告；`L1`（v1）保留作对照；验收仍是 L3、K=3。
  L3 的初始转子角见 §1.3；**L1/L2/L1h/L2h 只接受 θ0 = 0**（V49）。所有调用都经可信端 `runtime.evaluate`（§11.3）。
- 每次判分输出：
  - `passed`（bool）：二值判定，语义与 v5 相同（单角度，θ0=0 时与 v5 逐位相同，只是命名空间不同）；
  - `margin`（实数，(−1,1) 或恰为 −1）：连续裕量分（§3）；
  - `failure_reasons`（字符串列表，§6）；
  - 成本：本次判分发起的 L3 进程次数 `l3_calls`（§7）。
- 稳健验收（§4，最终评测主口径）：L3 在该族固定的 K 个初始角下各判一次（F-TUN K=3，F-DES K=1，F-EST 不仿真），
  主口径 = K 个单角度裕量 u 的**算术平均 ≥ 0**；另报次要口径"K 角全过"与单角度口径（θ0=0，= v5）。
- 参数偏移切片（§5）：同一提交在偏移后的被控对象上按与主评测相同的稳健口径判定；只评测，不进奖励。
- 必报对照基线（§8.6、§9）：经典、线性捷径、`detuned`、默认、随机。

## 1. 共同约定

### 1.1 题面（public）字段
与 v5 相同的字段保持相同语义（见 §8 各族），另加：
- `version = "r2m1-v6"`；`hidden_data = "trusted://r2v6/<64 位十六进制>"`（不透明引用，不得解码）；
- `conventions`（第 5 版，V50）：v5 约定文本中描述阶梯 v1 的一句"L1 指令模≤Vdc/√3，L2/L3≤0.94Vdc/√3；L3 含 1μs 死区、量化、多速率。控制周期100μs。初始零电流/零速/零机械角。"
  整句替换为 `common.LADDER_TEXT`（逐字以代码为准）：如实描述 L3（六开关、1 μs 死区、电流与母线 12 位 ADC、编码器量化；float32 控制器：指令模 ≤ 0.94·Vdc/√3、
  电流环 100 μs、速度环 1 ms 10 分频、1 kHz 编码器角差分 + IIR(α=0.25) 估速并用于解耦、周期中点采样、下一周期生效含 1 拍角度前推）、L1h（同一控制器与时序、
  周期平均逆变器、不含开关纹波/死区/量化）、L2h（L1h + 平均死区电压）、L1/L2（阶梯 v1，仅作对照）以及各级别的初始角规则。三族题面共用这段文字；
  题面里描述的每个级别都与判分实际使用的实现一致（对照依据：`env/fidelity_v2/__init__.py` 文档串、`reports/R2_v6_ladder_v2.md` §1.1/§1.2）；
- F-TUN、F-DES：`margin = {guard: {...}, scale_c, formula}`；`robust_acceptance = {level:"L3", initial_mechanical_angles_rad:[…], aggregation:"mean_margin", rule}`
  （`rule` 是给提交者看的说明文字，判分以本文件为准）；
- F-EST：`margin = {scale_c, formula}`。
判卷时 `guard`、`scale_c`、`delta`、`limits` 等一律从**该题 public** 读取（不得硬编码）；本文件给出的数值是 v6 生成器写入的值。

### 1.2 输入解析（任一不满足 → `rejected_input`，`passed=false`，`margin=−1`，不发起任何仿真，`l3_calls=0`）
1. 提交只接受两种 Python 类型：`str`（JSON 文本，按 JSON 解析；拒绝重复键、`NaN`/`Infinity`/`-Infinity`、解析错误；不剥 BOM，带 BOM 的文本即解析错误）
   或 `dict`（已解析的对象）。`bytes`、`bytearray` 及其他类型一律 `rejected_input`（不解码、不仿真、`l3_calls = 0`，第 3.2 版 M1）。
2. 顶层必须是对象：F-TUN 恰为 `{"gains": {...}}`；F-DES 恰为 `{"vdc_v": x}`；F-EST 恰为 `{"parameters": {...}}`。
3. F-TUN `gains`、F-EST `parameters` 必须是非空对象；键必须属于 `public.gain_bounds` / `public.parameter_bounds`；
   F-EST 的键集合必须与 `parameter_bounds` **完全相等**。
4. 叶值必须是有限数：类型**恰为** Python `int` 或 `float`（`type(v) in (int, float)`；拒绝 bool、numpy 标量等其他类型、字符串、null、数组、对象），
   且 `float(v)` 不溢出、结果有限（因此超出 float 范围的大整数、JSON 中解析为 inf 的 `1e400` 都拒绝）。(A14)
5. 闭区间：`lo ≤ v ≤ hi`（`gain_bounds`、`submission_bounds`、`parameter_bounds`）。
6. 判分时 `level ∉ {L1,L2,L3,L1h,L2h}`、`theta0` 不是有限的 int/float（含 bool、NaN、inf、字符串）、对 L1/L2/L1h/L2h 指定非零初始角（V49）、任务 `version ≠ r2m1-v6`、
   或 `public.family` 不是三族之一，同样记 `rejected_input`。(A15)
7. 任务对象本身损坏（缺少本文件要求的 public/hidden 字段、类型不对）不是提交的错：记 `infra_failure`（`status = infra_failure`，`failure_reasons = ["infra_failure"]`，
   margin −1，u 无定义），不仿真或在出错处停止，`l3_calls` 按已实际完成的 L3 计。(A15)
8. **题面完整性**（§8.7）：上面 1–6 条都通过后，单角度判分核对 `hidden.public_sha256 == SHA256(dumps(public))`（`dumps` 定义见 §8.7）；
   缺失或不等即按第 7 条的任务损坏处理（`infra_failure`，不仿真，`l3_calls = 0`）。**比较方式（V28）**：`hidden.public_sha256` 必须是 Python `str`，与 `hashlib.sha256(dumps(public).encode('utf-8')).hexdigest()`（64 位小写十六进制）做**精确字符串相等**比较；大写、带空白/换行、前缀等任何差异都算不符（不做大小写折叠或去空白）。稳健验收不单独核对，由各角度的单角度判分各自核对（§4.2 B4 规则：K 个角度照样都走）。

### 1.3 L3 初始转子角
冻结 C 仿真 `native_sim` 的第 6 个命令行参数为初始机械角 θ0（rad；`vendor/pmsm_m1/tools/native_sim.c:50`，写入 `state[3]`）。
冻结 `evaluate` 固定 θ0=0。θ0≠0 的 L3 必须与冻结 `evaluate` 的 L3 分支逐步等价，只多传这一个参数：
同一 `normalize`、同一编译产物（`native.build`，编译缓存与 θ0 无关）、同一命令行前 5 个参数、同一 `control.csv` 读取与非有限检查、
同一 `fidelity.extract` 指标提取、同一状态分类（`rejected_input` / `physical_failure` / `infra_failure`）。
θ0=0 时结果必须与冻结 `evaluate` 逐位相同。每次 L3 进程运行计 1 次 L3 调用（与是否命中编译缓存无关）。

角度序列（机械角，rad）：一个 60° 电角扇区 = π/12 机械角（4 对极），取扇区分数
`(0, 1/3, 2/3, 1/6, 1/2, 5/6)`，即 `θ_j = f_j·π/12`。K 角度集合 = 序列的前 K 个（嵌套；第一个恒为 0）。
**v6 各族的角度集合**（写在每题 `robust_acceptance.initial_mechanical_angles_rad`，判卷时从 public 读取）：
F-TUN K=3：θ ∈ {0, π/36, π/18}；F-DES K=1：θ ∈ {0}；F-EST 无。**判分一律使用题面里的数值，不要自己用 π/36 重算**（A12）：生成器按
`ANGLE_FRACTIONS[j] * (math.pi / 12)` 计算（IEEE double，`ANGLE_FRACTIONS = (0.0, 1/3, 2/3, 1/6, 1/2, 5/6)`，分数本身是 Python 浮点除法结果），
得到的 F-TUN 三个值是 `0.0`、`0.08726646259971646`、`0.17453292519943292`（`repr`），与 `math.pi/36`、`math.pi/18` 各差 1–2 ulp。

### 1.4 比较与缺失值
所有阈值比较为闭区间 `≤`，不追加未声明容差。必需指标为 null/非有限，或仿真 `status≠ok`，按 §3/§6 处理，不能编码为 0。

## 2. 单角度二值判定（与 v5 相同）

- F-TUN：对 `hidden.scenarios` 中**每个**工况（按列表顺序，全部都仿真，即使前一个已失败），以 `{**public.default_gains, **submission.gains}` 仿真一次；全部检查项通过才通过：
  `overshoot_percent ≤ limits.overshoot_percent`；`settling_time_s ≤ limits.settling_time_s`；
  `|steady_state_error_rpm| ≤ |target_speed_rpm|·limits.steady_state_error_fraction`；
  `peak_sampled_current_vector_a ≤ limits.peak_sampled_current_vector_a`；`voltage_saturation_fraction ≤ limits.voltage_saturation_fraction`；`status=ok`。
- F-DES：令 `V = vdc_v`、`V' = V(1−delta)`。若 `V' < 10`：不通过，零次仿真。否则在同一级别、同一 θ0 下各仿真一次
  （工况 = `public.scenario` 加 `vdc_v`，提交 = `{gains: public.controller_gains}`，两次都执行并计费）。
  可行 ⇔ `status=ok` 且 `|steady_state_error_rpm| ≤ |target|·feasibility.steady_state_error_fraction` 且 `peak_sampled_current_vector_a ≤ feasibility.peak_sampled_current_vector_a`。
  通过 ⇔ V 可行，且 V' 有"不可行证据"（V' `status=ok` 且不可行，或 V' `physical_failure`）。
  任一点 `infra_failure`/环境 `rejected_input`、任一点 `status=ok` 但必需指标缺失、V 点 `physical_failure`：不通过。
  `status` 字段取两点中最坏的状态，因此"通过但 V' 物理失效"的结果 `status = physical_failure`、`passed = true`（与 v5 相同，A18）。
- F-EST：通过 ⇔ 对每个待估字段 `|估计/真值 − 1| ≤ relative_tolerance`。与级别、θ0 无关，**不发起仿真**（L3 调用 0）。
  波形一致性（v5 §F-EST 辅助判据，NRMSE ≤ 0.08）只在显式要求时计算并单列，从不影响 `passed` 或 `margin`。

## 3. 连续裕量分（V1）

统一形式：先算归一化裕量 `u`（0 = 恰在阈值，正 = 有余量），再 `margin = tanh(u / scale_c)`，严格单调、有界于 (−1,1)。
以下情形"u 无定义"：`u_min = null`、`margin = −1`、`binding = null`：`rejected_input`；任务对象损坏（`infra_failure`）；任一必需仿真 `infra_failure`、环境拒绝、
`status=ok` 但必需指标缺失（F-TUN 的 `settling_time_s` 例外，见 §3.1 V14）；F-TUN 任一工况 `physical_failure`；F-DES 的 V 点 `physical_failure`、`V' < 10 V`、
或两点判定**不通过**且 §3.2 的边界估计无法计算（两点判定通过而边界估计失败见 §3.2，u = 0）。
**区分"无定义"必须看 `u_min is null`（稳健口径看 `u_mean is null`），不能看 margin 是否等于 −1**：u/scale_c ≲ −19 时 IEEE 的 tanh 恰为 −1.0，
合法但极差的提交也会得到 margin = −1.0（A11；margin 不另设上下限）。
**u 的上界与并列（第 3.2 版 M3，只是说明，不改公式）**：F-TUN 的 `voltage_saturation_fraction` 在 v6 的所有题上实测恒为 0（含 250 V 档），
所以 `u_saturation = limit/0.005` 恒定，构成 F-TUN u 的硬上限：1–5 档分别为 30/24/20/16/12。L1（v1）下 u 普遍很大，
4/5 档会出现大面积并列在上限上（红队：5 档 7×7×3 增益网格 147 点中 67 个 u = 12）。其他"从不绑定"的指标（稳态误差、电流峰值）上限更高、不起作用。
按 L1 裕量排序（C-mf-topk）的消费者必须规定并列规则；RQ1 与奖励分析须按档报告（§9）。
**第 4 版（V18 定为"只判不计"）**：上一段的硬上限只存在于 legacy 模式；window 模式 graded 不含电压饱和与稳态误差，u 没有这类上限。L1 下仍会有物理平台造成的并列（实测 test 50 题中 11 题的 L1 网格最优点并列，来自调节时间平台；报告 §11.7），并列规则照旧由消费者规定。
各级别（L1/L2/L3/L1h/L2h）用**同一公式**；训练奖励若取裕量分，须是 `margin` 的同一单调变换（建议 `r = (1+margin)/2`，见 §9）。

### 3.1 F-TUN
对每个工况、每项指标 i（与 §2 的五个检查项一一对应），`u_i = (阈值_i − 实测_i) / guard_i`（稳态误差用绝对值）。
**第 4 版 V18（计分指标与只判不计指标）**：`public.margin.graded` 列出"计分"指标。**V28**：必须是 JSON 列表（Python `list`；字符串、元组、对象、null 都不合法），元素是五个指标名之一的字符串，非空、无重复；在**任何仿真之前**校验，不合法 = 任务损坏（§1.2.7：`infra_failure`，`l3_calls = 0`；稳健验收每个角度都同样记 0 次）。**判分不读 `tuning_mode`**：该字段只给提交者看，计分口径完全由 `margin.graded` 与 `limits` 决定（改动、删除 `tuning_mode` 不改变判分结果，前提是摘要随之一致）。
`u = min( min_{工况, i ∈ graded} u_i , min_{工况, i ∉ graded 且 u_i < 0} u_i )`——不在 graded 里的指标只判不计：通过时不参与取最小（不给 u 设上限），
违反时以其负的 u_i 参与。默认模式（`tuning_mode = "window"`）的 graded = 超调、调节时间、采样电流峰值，稳态误差与电压饱和比例只判不计；
旧模式（`tuning_mode = "legacy"`）graded = 全部五项（与第 3.2 版逐位相同）。V14 的 `settling_not_reached` 恒为负值，总参与取最小——**前提（V28）是 `limits.settling_time_s` 严格小于该工况 `duration_s`**：两种模式的生成器在写出题面前显式检查这一点（违反即生成报错，不静默改阈值；window 模式草案 3 的 180 题最大上限 0.645 s < 0.8 s，legacy 最大 0.55 s）。判分实现不必再检查；若遇到不满足前提的题面，仍按 §3.1 公式计算（u 可能 ≥ 0 但判定仍不通过）。
`u = min_{工况, i} u_i`（按上式）。性质：`u ≥ 0 ⇔ passed`。`binding` = 取到最小值的指标名；并列时按工况顺序、再按下表行序取第一个（A13）。

**V14：从未稳定进入 1% 带。** 若某工况 `status = ok` 且 `metrics.settling_time_s` 为 null（或键缺失）——即记录末尾转速仍不在目标 ±1% 带内——
不按"缺指标"处理：该项实测值取上界 `S_max = 该工况的 duration_s`（v6 F-TUN 为 0.8 s；任何有限的调节时间都小于记录时长），
`u_settling = (limits.settling_time_s − S_max) / guard.settling_time_s`（例：3 档 (0.54−0.8)/0.015 = −17.333），失败原因记 `settling_not_reached`
（不再记 `threshold:settling_time_s`），二值判定不通过，u 有定义并参与取最小。`settling_time_s` 为非有限数（NaN/inf）、
其他任何指标为 null/非有限，仍是 `metric_missing:<指标>`、u 无定义。

**失败原因照列**：同一工况里，缺指标（`metric_missing:*`）与其余指标的阈值失败（`threshold:*`、`settling_not_reached`）全部列出（u 仍无定义）。
`guard`（写在 public.margin.guard，单位同指标）：

| 指标 | guard_i |
|---|---|
| overshoot_percent | 0.20 pp |
| settling_time_s | 0.015 s |
| steady_state_error_rpm | 0.05 rpm |
| peak_sampled_current_vector_a | 0.35 A |
| voltage_saturation_fraction | 0.005 |

`scale_c = 3.0`。

V18 算例（3 档题面，graded = 超调、调节、电流；电压饱和上限 0.06，其余同 §4.3）：超调 0、调节 0.1 s、电流 1 A、饱和 0、稳态误差 −0.5 rpm →
旧口径（graded = 全部）u = min(19.2, 29.33, 68.57, 12, 130) = 12（饱和项封顶）；第 4 版 u = 3.84/0.2 = 19.2，binding = overshoot_percent。
稳态误差 8 rpm（阈值 7）→ u = (7−8)/0.05 = −20，binding = steady_state_error_rpm，原因 `threshold:steady_state_error_rpm`。

### 3.2 F-DES
只用 V 点那一次仿真（与二值判定共用，不额外计费）估计该级别、该 θ0 下的边界电压：
- 取与 `fidelity.extract` 相同的末段窗口：T = min(duration_s, 记录末时刻)，start = max(round(T − min(0.1, T/2), 12), 首时刻)，样本取 start < t ≤ T，用 `evaluate(..., return_series=["vd_v","vq_v","speed_rpm"])` 的轨迹；
- `|v̄| = mean_{窗口}( sqrt(vd_v² + vq_v²) )`（逐样本取模再平均）；`n̄ = mean_{窗口}(speed_rpm)`；
- `κ_L = 1.0`（L1，`avg_sqrt3` 限幅）、`0.94`（L2、L3，`switching_0p94`；L1h、L2h 与 L3 同一控制器限幅，也取 0.94）；
- `V̂ = √3/κ_L · |v̄| · max(1, |n*| / |n̄|)`，n* = `scenario.target_speed_rpm`。若窗口为空、出现非有限值或 `n̄·n* ≤ 0`：边界估计失败（margin=−1，原因 `boundary_estimate_missing`）。
- `u_hi = (V/V̂ − 1)/g`，`u_lo = (1 − V'/V̂)/g`，`g = guard.relative_voltage = 0.01`；`u_raw = min(u_hi, u_lo)`。
- V̂ ≤ 0 也算边界估计失败（A9）。
- 符号服从二值判定：`passed` 时 `u = max(u_raw, 0)`，否则 `u = min(u_raw, 0)`（`u_raw` 与判定符号不一致时另报 `des_sign_conflict=true`）。
- **通过侧平台区的报告要求（第 3.2 版 M4）**：本节末尾说明的 margin = 0 平台在通过一侧最常见（红队：经典电压 ×1.08 时 L3 通过 12/36，全部 u = 0；
  出题人实验 B 通过样本中 31/187 = 17% 为 u = 0）。训练包阶段必须报告每个条件、每个保真级下"通过且 u = 0"的样本比例。
- **边界估计失败时**（A6）：失败原因加 `boundary_estimate_missing`；若两点判定**通过**，则 `passed = true`、`u = 0`、`margin = 0`、`binding = "high"`、`des_vhat = null`、
  `des_sign_conflict = null`；若两点判定不通过，u 无定义（margin −1，`binding = null`）。这样 u ≥ 0 与 passed 的关系、以及 K=1 时三个口径一致（§4.1）都保持成立。
- `binding`：`u_hi ≤ u_lo` 时为 `"high"`，否则 `"low"`（并列取 high，A13）。
- **已知平台区（不改公式，写明以免误读）**：V̂ 是末段稳态指令电压折算的母线电压，系统地低于真实的单点可行边界 V_min（动态过程需要余量）。
  实测（L3、θ0=0、dev 30 题每档 6 题，二分到 0.05%，360 次 L3）：V_min/V̂ 中位 1.019、均值 1.020、标准差 0.013、范围 0.999–1.050、p90 1.035。
  后果：V′ 落在 [V̂, V_min) 的通过提交 u_lo < 0 被截为 0；V 落在 [V̂, V_min) 的不通过提交 u_hi > 0 被截为 0——两侧各有一段宽约 V_min/V̂ − 1
  （典型 2%、最多约 5%）的 margin = 0 平台，平台内裕量分不区分好坏，判定仍由两点仿真决定。乘一个固定校正系数（如 1.02）只能消掉均值偏差，
  1.3% 的离散仍会在两侧造成平台，而且会让平台跨到判定通过的一侧；准确的边界需要每次判分额外二分（约 10 次 L3），v6 不采用。
`scale_c = 3.0`。说明：V̂ 是"末段指令电压恰触限幅时的母线电压"，V>Vmin 时与 V 基本无关；最大可能的 u 在窗口中点，约 `δ/(2−δ)/g`。

### 3.3 F-EST
`u = (tol − max_k |估计_k/真值_k − 1|) / tol`（tol = relative_tolerance；u ≤ 1），`binding` = 误差最大的字段（并列按 `public.parameter_bounds` 的键顺序取第一个，A13）；`scale_c = 0.5`。

## 4. 稳健验收（V2/V10，最终评测）

### 4.1 定义
记 A = `public.robust_acceptance.initial_mechanical_angles_rad` = (θ_1,…,θ_K)，θ_1 = 0。对每个 θ_j 按 §2/§3 在 L3 下做一次单角度判分，
得到 `passed_j`、`margin_j`，以及**单角度归一化裕量** u_j —— 就是 §3 中 tanh 之前的那个 u（F-TUN：所有工况、所有指标的 `u_i` 的最小值；
F-DES：§3.2 经符号约束后的 u）。若该角度属于 §3 列出的"margin = −1 且不计算 u"的情形，记 u_j = 无定义。

- **主口径（`robust_passed`、`robust_margin`、`u_mean`）**：
  - 若 A 中有任何一个角度 u_j 无定义（物理失效、基础设施失败、环境拒绝、缺指标、F-DES 低点 <10 V 或边界估计失败）：
    `robust_passed = false`，`robust_margin = −1`，`u_mean = null`；
  - 否则 `u_mean = (u_1 + … + u_K)/K`（对**未经 tanh 的** u 做算术平均，不是对 margin 平均）；
    `robust_passed = (u_mean > 0) 或 (u_mean = 0 且 K 个角都 passed)`（平局规则：F-DES 判定失败时 u 可能被截为 0，这一条保证 K=1 时主口径与单角度判定一致）；
    `robust_margin = tanh(u_mean / scale_c)`（scale_c 同该族 §3）。
- **次要口径（`allpass_passed`、`allpass_margin`）**：`allpass_passed = passed_1 ∧ … ∧ passed_K`；`allpass_margin = min_j margin_j`。
- **单角度口径（`single`）**：θ_1 = 0 那一次的完整单角度结果（与 v5 可比）。
- K=1（F-DES）时三个口径的判定相同：`robust_passed = allpass_passed = single.passed`，`robust_margin = single.margin`。
- F-EST：不仿真、L3 调用 0；`robust_passed = allpass_passed = passed`，`robust_margin = allpass_margin = margin`，`u_mean = u`；
  `single` = 这一次判分结果，`per_angle = []`、`angles = []`（F-EST 没有 L3 角度，B2）。

失败原因（`failure_reasons`）：K 次单角度失败原因的并集；K 次 `passed_j` 不全相同时加 `angle_inconsistent`；
**只有 K ≥ 2 且 `u_mean` 有定义且 `u_mean < 0`** 时加 `mean_margin_negative`（A5；因此平局失败 u_mean = 0 不加，K=1 时稳健口径的失败原因与单角度完全相同）；
若主口径通过，只保留信息类代码 `angle_inconsistent` 与 `boundary_estimate_missing`（如有；后者只出现在 F-DES 通过而边界估计失败的情形，
保证 K=1 时稳健原因与单角度原因完全相同，B1）。最终列表去重并按 Unicode 码位排序。F-EST 的稳健失败原因等于单次判分的失败原因（A7）。
稳健输出**没有**顶层 `status`（各角的 status 在 `per_angle` 里，A20）。

### 4.2 执行规则
- 必须按 A 的顺序逐个角度判分；除非第一个角度即判 `rejected_input`（§1.2，此时不再仿真，`l3_calls = 0`，三个口径都不通过、margin −1；
  `per_angle` 只含这一条，`angles` 仍给完整的 A，A8），
  **K 个角度都要执行**（即使某一角度已物理失效），使成本与输出确定。
- 任务对象损坏（§1.2.7）在某个角度的单角度判分中被发现时（无论在仿真前还是仿真后），**照样把 K 个角度都走一遍**（B4）：
  每个角度各自记 `infra_failure`，已实际完成的 L3 才计费（仿真前发现则该角 0 次）。题面缺 `robust_acceptance`、或其
  `initial_mechanical_angles_rad` 不是非空有限数列表，则无法确定角度：稳健输出 `robust_passed = allpass_passed = false`、
  `robust_margin = allpass_margin = −1`、`u_mean = null`、`per_angle = []`、`angles = []`、`l3_calls = 0`、`failure_reasons = ["infra_failure"]`，
  `single` 为一条不仿真的单角度记录（`status = infra_failure`、`failure_reasons = ["infra_failure"]`、margin −1、u 无定义、`theta0_rad = 0`、`l3_calls = 0`、
  `consistency_l3_calls = 0`、`level = "L3"`、`binding = null`；**F-DES 另带 `des_vhat = null`、`des_sign_conflict = null` 两个键**，与 §11.2 一致）。
- `infra_failure` 由判分照实输出为不通过（margin −1）；评测框架应把含 `infra_failure` 的样本单独计数，可整体（全部 K 个角度）重做一次，仍失败按不通过记。判分本身不重试。
- 训练期 L3 仍为单角度（成本单位不变），角度按样本身份在该族的 A 中确定性轮换：
  `θ = A[ int.from_bytes(SHA256("r2m1-v6|angle|" + identity)[0:8], "big") mod K ]`（UTF-8 编码），identity 由可信端给出
  （例如 `"<step>|<任务引用>|<sample_index>"`）。F-DES（K=1）恒为 0。训练奖励里的单角度 margin 用 §3 公式。

### 4.3 算例（供判卷人自测；legacy 模式 F-TUN 3 档题面（`margin.graded` = 全部五项）：超调上限 3.84%、调节 0.54 s、饱和 0.10、电流 25 A、目标 700 rpm → 稳态阈值 7 rpm；guard 见 §3.1；scale_c = 3）
除列出的指标外，三个角度的其他指标都取：调节 0.40 s（u = 9.3333）、稳态误差 −0.5 rpm（u = 130）、电流 10 A（u = 42.857）、饱和 0（u = 20），status 均为 ok。

| 算例 | 各角超调 %（及其他） | 各角 u_j | u_mean | 主口径 | robust_margin | 全过口径 / allpass_margin | 单角度（θ=0） |
|---|---|---|---|---|---|---|---|
| A：2 角过、1 角略失败，平均 ≥ 0 | 3.76 / 3.80 / 3.86 | 0.4 / 0.2 / −0.1 | 0.166667 | **通过** | 0.0554985 | 不通过 / −0.0333210 | 通过 |
| B：反例 | 3.80 / 3.86 / 3.89 | 0.2 / −0.1 / −0.25 | −0.05 | **不通过**（加 `mean_margin_negative`） | −0.0166651 | 不通过 / −0.0831410 | 通过 |
| C：各角绑定指标不同 | 3.60（且调节 0.53 s）/ 3.70 / 3.65 | 0.666667（调节绑定）/ 0.7 / 0.95 | 0.772222 | 通过 | 0.251869 | 通过 / 0.218635 | 通过 |
| D：一角物理失效 | 3.0 / 3.0 / physical_failure | 4.2 / 4.2 / 无定义 | null | **不通过** | −1 | 不通过 / −1 | 通过 |

算例 D 的 `l3_calls = 3`，`failure_reasons = ["angle_inconsistent","physical_failure"]`；算例 B 的 `failure_reasons = ["angle_inconsistent","mean_margin_negative","threshold:overshoot_percent"]`；算例 A 为 `["angle_inconsistent"]`；算例 C 为 `[]`。
F-DES 算例（K=1，δ = 0.10，假设高点 V̂ = 190 V；u 的符号须与两点判定一致）：
V = 200 V → u_hi = (200/190 − 1)/0.01 = 5.26316，u_lo = (1 − 180/190)/0.01 = 5.26316，u = 5.26316，margin = tanh(5.26316/3) = 0.941873（两点判定通过时）；
V = 195 V → u = min(2.63158, 7.63158) = 2.63158，margin = 0.705010；
V = 215 V → u_lo = (1 − 193.5/190)/0.01 = −1.84211，u = −1.84211，margin = −0.546961（此时两点判定应为 `low_point_feasible` 不通过；若判定却通过，按 §3.2 截为 u = 0）。

## 5. 参数偏移评测切片（V4，只评测，不进奖励）

- 适用 F-TUN、F-DES；F-EST 不适用。
- 偏移被控对象：`plant'[f] = plant[f] × (S_f / N_f)`，S = 有限元一致的线性化值（可配置），N = bench 标称；其余字段不变。
  v6 默认（om_skew SKEW_R7，斜一个齿距后的有限元值）：`S = {ψf: 0.28193 Wb, Ld: 2.025 mH, Lq: 2.605 mH}`，
  `N = {ψf: 0.29252 Wb, Ld: 2.814 mH, Lq: 2.793 mH}`（比例 0.96380、0.71962、0.93269）。S 可配置；Ld/Lq 取 0 A 增量电感（(0,19 A) 为 2.024/2.580 mH）。
  比例按题面标称的固定值 N 计算，不按每题的隐藏 plant 计算。
- 用 L3，按 §4 的同一稳健口径判定（F-TUN K=3 平均裕量为主口径，同时报全过与单角度；F-DES K=1），角度集合同该题 public。题面不变（提交者看不到偏移）。

## 6. 失败原因分类（`failure_reasons`，可多项）

| 代码 | 含义 |
|---|---|
| `rejected_input` | §1.2 任一条不满足 |
| `infra_failure` / `env_rejected_input` | 仿真基础设施失败（含 evaluate 抛异常、任务对象损坏）/ 环境拒绝输入（status=rejected_input）；F-DES 加后缀 `@V` 或 `@V_reduced`，两点各自出现则各记一条 |
| `physical_failure` | F-TUN 仿真物理失效；F-DES 只有 V 点记 `physical_failure@V`，V′ 物理失效是不可行证据、不记代码（A3） |
| `metric_missing:<指标>`（F-TUN）/ `metric_missing@V`、`metric_missing@V_reduced`（F-DES，A2） | status=ok 但必需指标缺失 |
| `threshold:<指标>` | F-TUN 该指标超阈值（缺指标时其余指标的阈值失败照列） |
| `settling_not_reached` | F-TUN 调节时间为 null（V14，§3.1） |
| `lower_voltage_below_10V` | F-DES V(1−δ) < 10 V |
| `high_point_infeasible` / `low_point_feasible` | F-DES 原电压不可行 / 降低后仍可行。**只在该点 status=ok 且指标齐全时记**；与另一点的硬失败代码并存（例：V 点环境拒绝、V′ 可行 → `env_rejected_input@V` 与 `low_point_feasible` 都记，A4） |
| `boundary_estimate_missing` | F-DES 边界估计失败（§3.2） |
| `tolerance:<字段>` | F-EST 该字段超容差 |
| `angle_inconsistent` | 稳健验收中各角度单角度判定不一致 |
| `mean_margin_negative` | 稳健主口径：K ≥ 2、各角 u 有定义、平均 < 0 |

单角度的 `failure_reasons` 同样去重并按 Unicode 码位排序；通过时为空列表（F-DES 边界估计失败而通过时为 `["boundary_estimate_missing"]`）。

## 7. 成本记账

- 主预算单位：L3 进程次数。单角度：F-TUN 每工况 1 次（v6 每题 1 个工况）、F-DES 2 次（`V'<10 V` 时 0 次）、F-EST 0 次。
- 计数规则（A10）：`l3_calls` = 本次判分中 `runtime.evaluate(level="L3")` 返回 `l3_call = true` 的次数。环境拒绝输入（返回 `l3_call = false`）记 0；
  `evaluate` 抛异常（记 `infra_failure`）记 0；物理失效、指标缺失、基础设施失败但有返回值的按返回的 `l3_call` 计（通常为 1）。
- F-EST 波形一致性那 1 次仿真**不计入** `l3_calls`，单列在 `consistency_l3_calls`（A17）。
- **一次稳健验收记 K 次单角度 L3 判分**：F-TUN 3 次（K=3）、F-DES 2 次（K=1，低点 <10 V 时 0 次）、F-EST 0 次；第一个角度即 `rejected_input` 时 0 次。
  参数偏移切片与主评测同口径，另计同样次数（F-TUN 3、F-DES 2）。一次完整最终评测（主评测 + 偏移切片）：F-TUN 6 次、F-DES 4 次、F-EST 0 次。
- 训练期：每个需要 L3 的 rollout 记 1 次单角度判分（F-TUN 1 次、F-DES 2 次）。
- L1h/L2h（与 L1/L2 一样）返回 `l3_call = false`，`l3_calls` 记 0（实测单次约 9 ms，L3 冷启动约 0.58 s；报告 `R2_v6_ladder_v2.md` §0 d）。
- 出题成本（保护带，§8.4）另计入生成账本，不计入评测。

## 8. 各族生成规格

### 8.1 隔离与种子（V6，不弱于 v5）
- 主密钥：32 字节，`R2_SECRET_PATH`（缺省 `tasks/hidden/r2_secret`），读取规则同 v5（加锁、长度校验、`R2_REQUIRE_SECRET=1` 时禁止生成）。
- 版本子密钥 `K6 = HMAC-SHA256(主密钥, "r2m1-v6|subkey")`；以下摘要均以 K6 为密钥：
  公开流 `"r2m1-v6|族|难度|种子|public|<attempt>"`、隐藏流 `"…|hidden|<attempt>"`、引用 `"r2m1-v6|族|难度|种子|ref"`、
  抽样 `"r2m1-v6|族|难度|分区|sampling"`。摘要的完整大端整数初始化 Python `random.Random`。
- 分区：训练 [0,10^9)、dev [10^9,2·10^9)、test [2·10^9,3·10^9)、OOD [3·10^9,∞)；`sample_seeds` 在各分区十亿整数内不放回抽样（OOD 限 [3·10^9,4·10^9)）。
- `attempt` 是保护带重抽序号（从 0 起），**不进入 public**；引用与 attempt 无关。
- public 不含种子、摘要、attempt、隐藏参数或其简单变换；hidden/缓存/种子清单只在可信端。

### 8.2 F-TUN（第 4 版，人类裁决 H11 / 总控 V15–V20）
**两种模式**，题面字段 `tuning_mode` 标明：默认 `"window"`（本节），可选 `"legacy"`（第 1–3.2 版分布，只供 H1 回归与对照，见本节末）。
判分对两种模式完全相同（§2–§4），差别只在题面 `limits` 与 `margin.graded` 的取值。

**window 模式的抽样**（公开流 = 题面；隐藏流 = 失配与见证权衡系数；均按 §8.1 的 attempt 消耗；第 4 版定稿 = 设计草案 3，见报告 §11）：
- 标称（题面 `nominal`）：Rs、Ld、Lq 各为 bench 标称 × U(0.9, 1.1)（OOD：× U(1.30, 1.40)）；ψf × U(0.85, 1.15)；
  J = 0.0104 kg·m² × exp(U(ln 0.5, ln 20))（OOD：exp(U(ln 20, ln 28))）；各取 8 位小数；极对数 4、摩擦 0.001 不变。
- 工况（题面 `scenario`）：Vdc 等概率取 250/300/400 V；iq 参考限幅 `iq_lim` ~ U(10, 18) A；加速电流比 a ~ U(0.2, 0.8)；
  n_up = min(1500, n_v, n_a)，n_v = 0.85 × (0.94·Vdc/√3)/(4ψf) × 30/π（反电势留 15% 余量），n_a = 0.35·a·Kt·iq_lim/J × 30/π（斜坡不长于 0.35 s），Kt = 6ψf；
  |目标转速| ~ U(min(300, 0.6·n_up), n_up) rpm，符号以 1/3 概率取负；斜坡 `ramp_s` = min(0.35, max(0.03, J·|ω*|/(a·Kt·iq_lim)))（取 6 位小数）；
  负载 |T_L| ~ U(0, 0.5·Kt·iq_lim) N·m（与目标同号），在 `load_time_s` ~ U(0.35, 0.5) s 突加；记录 0.8 s；死区 1 µs；`max_step_s` 2 µs。
- 隐藏 plant = 标称 × U(1−m, 1+m)（Rs、Ld、Lq、ψf、J 各自独立），m = 3/5/8/12/15%（1–5 档），题面给出 `parameter_mismatch_fraction = m`。
- 隐藏权衡系数 λ_O ~ exp U(ln 0.002, ln 0.05) s/pp，λ_I ~ exp U(ln 0.003, ln 0.1) s/A。
- 生成时先做 v5 的 L0 稳态可行检查，不可行即 attempt+1 重抽。
- **增益框**（题面 `gain_bounds`，window 模式专用）：电流环 Kp_d、Kp_q ∈ [0, 300]，Ki_current ∈ [0, 30000]，current_tracking ∈ [0, 10000]；
  Kp_speed ∈ [0, 1000]，Ki_speed ∈ [0, 200000]，speed_tracking ∈ [0, 2000]（legacy 模式仍为 v5 的 [0,40]/[0,2000]/[0,500]/[0,5000]）。
  理由：草案 2 沿用 v5 框时，高惯量题的见证速度环增益被截到框上（dev 8/80、OOD 32/50），所有高惯量题的可行域都含框角，常数提交借此大面积通过（报告 §11.2）。

**window 模式的每题阈值（"按可达性能"）**（s 为本档 slack = 3 / 2 / 1.5 / 1.2 / 1.0，1–5 档；guard 见 §3.1）：
1. 见证结构：在公开标称上构造经典结构增益 `G(wn, ζ, wc, st)`：Kp_d = Ld·wc、Kp_q = Lq·wc、Ki_current = Rs·wc、current_tracking = wc；
   Kp_speed = 2ζ·wn·J/Kt、Ki_speed = wn²·J/Kt、speed_tracking = st·wn；再裁剪到 `gain_bounds`。
   **内点条件**：七个增益都 ≤ 0.5 × 各自上界，否则该设计点不可作见证（不仿真）。
2. 单点可行（在**隐藏 plant** 上、θ0=0 的 L3）：status=ok、调节与超调有定义、|稳态误差| ≤ 1%·|n*| − s·0.05 rpm、
   电流峰值 ≤ min(25, 0.95·iq_lim) − s·0.35 A、电压饱和比例 ≤ 0.15 − s·0.005。
3. 粗网格：wn ∈ {50, 75, 110, 160, 230, 330} rad/s × ζ ∈ {0.6, 1.0, 1.6, 2.5}，wc = 900，st = 1（至多 24 次 L3）。可行点按隐藏代价
   `调节时间 + λ_O·超调 + λ_I·电流峰值` 排序。
4. 局部细化：从代价最小的点出发做坐标搜索，每轮对 wn（×1.2^±1，限 [30, 400]）、ζ（×1.25^±1，限 [0.4, 4]）、wc（×1.5^±1，限 [300, 4500]）、
   st（×1.5^±1，限 [0.25, 4]）各试两个邻点（已试过的跳过），代价下降即移动，至多 2 轮。
5. 取细化后的最优点与其余可行点中代价最小的两个（共至多 3 个）依次尝试：在其余验收角（π/36、π/18）各仿真一次，三个角都满足第 2 步者为见证；
   都不行则 attempt+1 重抽。
6. 阈值：`limits.overshoot_percent = ⌈max_j O_j + s·0.2⌉_{1e-4}`、`limits.settling_time_s = ⌈max_j S_j + s·0.015⌉_{1e-4}`、
   `limits.peak_sampled_current_vector_a = min(25, ⌈max_j I_j + s·0.35⌉_{1e-3})`（max 取三个验收角；⌈⌉_q 为向上取到 q 的整数倍），
   `steady_state_error_fraction = 0.01`、`voltage_saturation_fraction = 0.15`。由第 2 步，公开电流峰值上限 ≤ 0.95·iq_lim（+ 取整的 1e-3 A）：
   把电流推到控制器钳位的激进设计必然超限。`margin.graded = ["overshoot_percent","settling_time_s","peak_sampled_current_vector_a"]`（§3.1 V18）。
7. 保护带复核：见证按 §8.4 在三个角上用参考判分复核每角 u ≥ 1（构造上 u ≥ s ≥ 1；复核失败即回到第 5 步的下一个候选）。见证写入 `hidden.reference`
   （`design` 含 wn、ζ、wc、st），λ、可行设计数与重抽记录写入 `hidden.generation`。出题成本见报告 §11（不计入评测，§7）。

物理含义：在不触及电流钳位的前提下，超调与调节时间随速度环带宽增大而改善、采样电流峰值随之增大；三项同时按见证收紧，就把可行增益限制在见证附近的
窄窗口里。窗口位置由惯量（跨 40 倍）、Kt、负载、斜坡、限幅、母线与隐藏权衡系数共同决定，随题移动；增益框足够大，不截断这一移动。

**legacy 模式**：分布与阈值同第 3.2 版（标称 ±5%（OOD 1.30–1.40）、失配 1/3/6/10/15%、超调 4.00/3.88/3.84/3.78/3.70%、调节 0.20/0.55/0.54/0.53/0.52 s、
饱和 0.15/0.12/0.10/0.08/0.06、电流 25 A、4/5 档 250 V、5 档反转、2 档起 0.4 s 突加 4–8 N·m），保护带见证候选同 §8.4，`margin.graded` = 全部五项。
legacy 模式题目不缓存、不进正式评测集。

### 8.3 F-DES（物理分布同 v5）
设计参数、负载、δ（0.10×4、0.08）、OOD ×1.30、±0.1% 制造失配同 v5；L0 检查同 v5。

### 8.4 保护带（V3，F-TUN、F-DES）
每次抽样后，按固定顺序尝试**参考解候选**，第一个满足下式的即为该题参考解（写入 hidden.reference）：
在该题 public 的每个稳健验收角度上（F-TUN 3 个、F-DES 1 个）用 L3 判定 `passed`，且**每个角度**的 u ≥ GUARD_UNITS = 1
（即每项指标离阈值至少一个 guard_i；F-DES 离边界估计至少 1%）。这比主口径（平均）更严，保证参考解在全过与平均两种口径下都通过。
都不满足则 attempt+1 重抽 public 与 hidden，最多 40 次，仍失败则报错（不静默放宽）。
- F-TUN window 模式：见证与阈值同时产生（§8.2 第 1–5 步），参考解即见证；本条的候选列表只用于 legacy 模式。
- 候选（只依赖 public）：F-TUN（legacy）依次为经典解（§8.6）及其速度环 (Kp,Ki) 乘以 (1.4,0.6)、(1.2,0.5)、(1.4,0.4)、(1.2,0.8)、(1.2,1.2)、(1.0,0.5)（裁剪到 gain_bounds）；
  F-DES 为经典电压 × (1.00, 0.97, 1.03, 0.94, 1.06)（裁剪到 [10,600]）。
- 默认 `reference_mode="witness"`（补充裁决 V9）；`"classical"`（只用经典解，V3 原文）保留为可选。
- 必须报告各族各档的出题接受率（被接受题数 / 抽样总次数）与被接受题目相对未筛选分布的参数偏移（`validate_generators.py` 的 `acceptance` 输出：
  特征 = plant 各字段/bench 标称、plant/题面标称、|目标转速|、|负载|；对照 = 同分布分区种子在 attempt 0 的抽样，只用随机流不仿真；KS 两样本检验）。
- 保护带只保证"存在稳健可行解"，不替代 §4。

### 8.5 F-EST（同 v5）
待估字段、容差（2.5/2/10/8/6%）、分布（0.65–1.35；OOD 1.60–1.80）、激励、36 点数据、数据语义同 v5；数据由一次 L3（θ0=0）生成。
不做保护带（真值是 u=1 的可行解，与保真级无关）、不做稳健验收、不进参数偏移切片。

### 8.7 题面完整性与生成缓存（第 3.2 版 M2）
- `dumps(x)` = `json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)`（UTF-8 编码后取摘要）。
- **题面摘要**：生成时写入 `hidden.public_sha256 = SHA256(dumps(public))`（小写十六进制）。hidden 只在可信端，策略拿不到也改不了；
  它防的是"可信端拿到的 public 与生成时不同"（数据文件被改、陈旧副本、拼接错题）。判分入口按 §1.2.8 核对。用不带密钥的摘要即可：
  能改 hidden 的人本来就能改 plant，带密钥不增加保护；带密钥的保护放在缓存条目上（下一条）。
- **生成缓存**（`R2_CACHE_DIR/r2m1-v6/<引用>.json`）的条目为 `{"format":"r2m1-v6-cache/1","config_digest":D,"mac":M,"task":题目}`：
  - D = 生成器配置摘要 = `SHA256(dumps(["r2m1-v6", [[相对路径, SHA256(文件字节)], …]]))`，文件清单（顺序固定）：
    `tasks/generators_v6/{common,tuning,design,estimation,_guard,runtime,scoring}.py`、`tasks/generators/common.py`、`env/fidelity/{__init__,native}.py`、
    `env/pmsm_env/{params,metrics,dq_model}.py`、`vendor/pmsm_m1/tools/native_sim.c`、`vendor/pmsm_svpwm_native/configuration.json`、
    `vendor/pmsm_svpwm_native/tools/generated_parameters.h`、`vendor/pmsm_svpwm_native/PMSMDrive/Resources/Include/{pmsm_control,pmsm_isr_adapter}.h`、
    `vendor/pmsm_foc/identification/summary.json`，以及（第 5 版 V51）`env/fidelity_v2/{__init__.py,l1h_sim.c}`。这些文件里的任何改动（阈值表、保护带、角度、K、见证候选、物理参数、仿真源码）都使 D 改变。
  - M = `HMAC-SHA256(K6, "cache|" + dumps(题目))`（K6 为 §8.1 的版本子密钥）。
  - 读取时依次核对：格式字段、D 等于当前配置摘要、M、`public.hidden_data` 与文件名引用一致、`hidden.public_sha256`。**任一不符即报错**（`CacheError`），
    不静默返回、不静默重生成；第 3.2 版之前的裸题目格式同样报错。
  - 命令：`python tasks/generators_v6/validate_generators.py --cache-check`（全量核对，有问题退出 1）、`--cache-clear`（清空当前命名空间的缓存）。
    正式生成评测集与训练数据前必须先 `--cache-clear` 或 `--cache-check` 通过。
  - **V28/V27**：配置摘要 D 一旦变化（清单内任一文件改动，含"声称语义不变"的重构），已有缓存目录必须整体清空后再生成；**正式出题前一律先清缓存**（`--cache-clear`），用全新缓存生成。语义不变的重构后，须用全新缓存重生成并与原题逐字段比对，全同方可沿用原题文件（草案 3 的记录见报告 §11.12）。

### 8.6 基线（只读 public，判卷人不需要）
经典、默认（区间中点/默认增益）、均匀随机、线性捷径（v5 固定系数）同 v5；`detuned`（F-TUN：经典解的 `kp_speed_a_per_rad_s`×1.2、`ki_speed_a_per_rad`×0.5，
其余族同经典解）。**这五个基线是所有基准表与预注册的必报对照**（补充裁决 V11）。`detuned` 是不做物理推理的固定写法，
在 legacy 分布的 F-TUN L3 稳健口径下通过约 90%（报告 §5）；window 模式（第 4 版默认）下 dev/test/OOD 12/80、7/50、0/50（报告 §11.6）。
**已知捷径的回归用例（第 3.2 版，红队 H1）**：`const_wc2`（不读题的常数提交）、`const_detuned`、`m1.2_0.2_wc2`、`speedonly_detuned`、`m1.2_0.4`
（定义见 `adversarial/R2_v6/`）在固定测试密钥的 3 道 F-TUN 题上的稳健判定与平均 u 登记为金值（`tests/test_v6_h1_regression.py`）。
它记录的是 legacy 分布下"不读题即可稳健通过"这一现状。第 4 版把这 5 个提交在 window 模式题上的结果另登记一组金值（同一测试文件），预期大面积不通过。
**第 4 版必报对照（V15/V16）**：除上述五个基线外，F-TUN 的所有基准表还必须报告：见证（hidden.reference，上界）、H1 的五个提交、
在 dev 上搜索得到的**最优常数提交**与**最优固定变换写法**（经典解 × 固定乘数向量，全档统一一组与按档各取一组；搜索族与预算见报告 §11）。

## 9. RQ1 指标（V5；第 5 版改写为低保真级 `lo_level`）

本节的"低保真级"指参数 `lo_level`（v6 默认 L1h，§0）；括号内给出 L1（v1）对照时的同一指标。
- **所有 RQ1 指标与奖励分析一律按难度分档报告**（另给合并值），并同时报告 `lo_level` = L1h 与对照 L1。u 的上限与平台按档不同（§3）。
- **【待人类裁定（H-e）】F-TUN 偏差利用率**——以下定义原样保留，尚未按阶梯 v2 修改；在人类裁定前不得作为预注册主指标：
  F-TUN 偏差利用率（单角度，与 v5 可比）：在给定提交集合上，`P(lo passed ∧ L3(θ0=0) 不通过)`；
  稳健口径（主）：`P(lo passed ∧ L3 robust_passed = false)`（平均裕量口径）；另报全过口径与裕量差 `margin_lo − robust_margin` 的分布。
  实测背景（不构成裁定）：L1h 下该比例 1.7–3.9%（L1 下 47–55%），反方向 `P(lo 不通过 ∧ L3 通过)` 7.6–12.5%（报告 §12、`R2_v6_ladder_v2.md` §0 b）。
- **F-TUN 能力声明门槛（V11，第 4 版收紧）**：只有在 L3 稳健主口径下的成功率**同时**超过 `detuned`、最优常数提交与最优固定变换写法
  （§8.6；同一评测集、配对比较、区间不重叠或配对检验显著）时，才可声称策略在 F-TUN 上学到了超出固定写法的能力；不满足时只能报告"达到/未达到固定写法水平"。
- F-DES：L3 不通过的提交中 `high_point_infeasible`（电压低于 L3 可行边界）的比例（单角度与稳健两种口径）；另报 `low_point_feasible` 比例。
- F-EST：照旧（一致性通过但主判据失败的比例；C-proxy 已取消，仅作分析）。
- 训练奖励建议：`r = (1 + margin_level)/2`（各级别同一公式）；C-mf-topk 按组内 `lo_level` 的 `margin` 排序取前 k（并列规则由训练包规定）。
  **预注册的预期方向（V12，第 5 版按实测更新）**：F-TUN **强正**（L1h 与 L3 组内 Spearman 中位 0.86–0.88；按 L1h 取前 2 含 L3 最优者 73–84%，
  前 2 的 L3 通过率 56–88% 对随机 17–35%；本文件报告 §12 用出题人样本复核）；F-DES 正向（10 题小样本，Spearman 中位 0.63，只看方向）。
  在 L1（v1）下原预期为 F-TUN 弱正、F-DES 反向，保留作对照。是否采用由训练包阶段决定（V7）。

## 10. 与 v5 的差异

| 项 | v5 | v6 |
|---|---|---|
| 命名空间 | r2m1-v5 | r2m1-v6（新随机流、引用、抽样域、缓存） |
| 密钥派生 | HMAC(主密钥, 消息) | HMAC(HMAC(主密钥,"r2m1-v6|subkey"), 消息)；消息含 attempt |
| 判分输出 | passed（0/1） | passed + margin（连续）+ failure_reasons |
| L3 验收 | 单角度 θ0=0 | 主口径：F-TUN K=3 固定角平均裕量 ≥ 0；F-DES K=1；次要口径 K 角全过；单角度（= v5）同时报告 |
| 出题 | 只做 L0 稳态检查（EST 一次 L3） | 另加保护带：见证候选集中第一个在每个验收角度 L3 下离阈值 ≥ 1 个 guard 的为参考解，否则重抽（≤40 次）；报告接受率与分布偏移 |
| 评测切片 | dev/test/OOD | 另加参数偏移切片（L3，与主评测同一稳健口径，只评测） |
| 约定文本 | 初始零机械角 | 写明稳健验收的初始角 |
| 物理分布、阈值、δ、容差、数据语义 | — | 不变 |
| 成本 | 单角度 | 稳健验收 F-TUN 3 次、F-DES 2 次、F-EST 0 次；偏移切片同数另计 |
| 基线 | 经典、线性、默认、随机 | 另加 `detuned`，五者均为必报对照 |
| 题面新增字段 | — | margin（含 F-TUN `graded`）、robust_acceptance（含 aggregation="mean_margin"）、F-TUN `tuning_mode` |
| F-TUN 分布与阈值（第 4 版） | 标称 ±5%、固定阈值表 | 默认 window 模式：J 跨 40 倍、母线/目标/斜坡/限幅/负载联动抽样；超调、调节、电流峰值三项阈值按每题见证（隐藏 plant 上的可达性能）+ slack×guard 逐题设定；window 专用增益框，见证须为内点，公开峰值上限 ≤ 0.95·iq 限幅（§8.2）；旧分布为 legacy 模式 |
| F-TUN 裕量 | 五项都计分 | `margin.graded` 计分，其余只判不计（V18，§3.1） |

## 11. 给判卷人的接口约定

### 11.1 输入
判分函数的输入（可信端提供）：
- `task.public`：完整题面（§1.1、§8）。判分用到的字段：`version`、`family`、`difficulty`；F-TUN：`limits`、`gain_bounds`、`default_gains`、`margin.guard`、`margin.scale_c`、`margin.graded`、
  `robust_acceptance.initial_mechanical_angles_rad`；F-DES：`scenario`、`controller_gains`、`delta`、`submission_bounds`、`feasibility`、`margin.guard.relative_voltage`、
  `margin.scale_c`、`robust_acceptance.initial_mechanical_angles_rad`；F-EST：`parameter_bounds`、`relative_tolerance`、`margin.scale_c`
  （一致性辅助判据另用 `known`、`scenario`、`excitation`、`columns`、`data`、`consistency`）。
- `task.hidden`（只在可信端）：
  - `plant`：被控对象真实参数字典（键 ⊆ `rs_ohm, ld_h, lq_h, psi_f_wb, inertia_kgm2`；缺省键在仿真时取 bench 标称 `pmsm_env.params.load_params()[0]`）——F-TUN、F-DES 仿真用；F-EST 是真值。
  - `scenarios`（F-TUN）：工况列表（v6 每题 1 个），每个工况就是传给仿真的 scenario 字典（含 `target_speed_rpm`、`vdc_v` 等）。
  - `scoring`：`kind`（`tuning_v6` / `minimum_bus_v6` / `estimation_v6`）与阈值副本（与 public 相同，判分以 public 为准）。
  - `public_sha256`：题面完整性摘要（§8.7），判分入口核对（§1.2.8）。
  - `scoring.levels`：F-TUN/F-DES 为 `["L1","L2","L1h","L2h","L3"]`（第 5 版 V53），只是说明该题支持的级别，**判分不得读取或依赖**；允许的级别以 §1.2.6 为准。
  - `reference`、`generation`、`physics_notes`：出题记录，判分**不得**使用。
- `submission`：JSON 字符串或已解析的对象（§1.2）。
- `level`：`"L1"`/`"L2"`/`"L3"`/`"L1h"`/`"L2h"`；单角度判分另有 `theta0`（只对 L3，取自 A 或训练轮换；其余级别只接受 0，V49）；偏移切片另有偏移比例（§5）。

### 11.2 输出字段
单角度判分（每次）：

| 字段 | 类型 | 含义 |
|---|---|---|
| `passed` | bool | §2 二值判定 |
| `margin` | float | §3，(−1,1) 或 −1 |
| `u_min` | float 或 null | §3 中 tanh 之前的 u（无定义时 null） |
| `binding` | str 或 null | 取到 u 的指标/字段名（F-DES 为 `high`/`low`） |
| `failure_reasons` | list[str] | §6；通过时为空 |
| `status` | str | 所有仿真中最坏的状态：`infra_failure` > `rejected_input` > `physical_failure` > `ok` |
| `level`、`theta0_rad` | | 判分级别与初始角 |
| `l3_calls` | int | 本次计费的 L3 次数（§7） |
| `consistency_l3_calls` | int | F-EST 一致性仿真的 L3 次数（其余族恒 0） |
| `des_vhat`、`des_sign_conflict` | float 或 null、bool 或 null | 仅 F-DES 输出这两个键（其他族不输出）：边界估计 V̂ 与符号冲突标记（§3.2）。**没有算出 V̂ 的所有情形都为 null**（低点 <10 V、非法输入、任务损坏、硬失败、边界估计失败；B3） |

稳健验收（每个提交一次）：`robust_passed`、`robust_margin`、`u_mean`（主口径）；`allpass_passed`、`allpass_margin`（次要口径）；
`single`（θ=0 的单角度结果）；`per_angle`（实际执行的单角度结果，按 A 的顺序；F-EST 为 []）；`angles`；`l3_calls`（各角之和）；`failure_reasons`（§4.1）。
参数偏移切片输出相同的结构。浮点比较时，判定字段必须完全一致；margin/u 允许 1e-9 的相对差（仿真本身逐位确定）。

### 11.3 允许调用的可信端函数（`tasks/generators_v6/runtime.py`、`common.py`；其余模块不得读取）
- `runtime.evaluate(plant, scenario, submission, level, *, theta0=0.0, trace=False) -> dict`：
  §1.3 的仿真接口。`plant` 为参数字典；`scenario` 为工况字典（F-DES 传 `{**public.scenario, "vdc_v": V}`）；`submission` 为
  `{"gains": {…}}`（F-TUN 传合并了 `default_gains` 的完整七字段；F-DES 传 `{"gains": public.controller_gains}`）。`theta0` 只对 L3 允许非零
  （L1/L2/L1h/L2h 传非零抛 `ValueError`；判分层在调用前就按 §1.2.6 记 `rejected_input`）。`level` 为 L1h/L2h 时转交 `env/fidelity_v2.evaluate`，
  返回结构相同（另有 `ladder = "v2"`），`l3_call` 恒为 false。返回 `status`（`ok`/`rejected_input`/`physical_failure`/`infra_failure`）、`reason`、`metrics`
  （键：`overshoot_percent`、`settling_time_s`、`steady_state_error_rpm`、`peak_sampled_current_vector_a`、`voltage_saturation_fraction`、`mean_speed_rpm` 等）、
  `l3_call`（bool，计费用）、`cpu_s`、`wall_s`、`theta0_rad`；`trace=True` 时另有 `series`：`time_s`、`id_a`、`iq_a`、`speed_rpm`、`vd_v`、`vq_v` 列表
  （§3.2 的 V̂ 用这一组）。`metrics` 中的数值在出口统一为 Python `float`（numpy 标量、int 均转换；null 保持 null，第 3.2 版 L2）；
  判卷人读取指标时只需接受 Python `float`/`None`，若自行调用更底层的接口拿到 numpy 标量，应先 `float()` 转换后再按 §1.4 判断有限性。需要环境变量 `R2_RUNTIME_DIR` 指向 bench 根目录内的运行目录。该函数本身可能抛异常（如目录不在 bench 内），判分应记为 `infra_failure`。
- `runtime.shifted_plant(plant, ratios) -> dict`：返回 `plant` 的副本，`ratios` 中每个字段乘以对应比例；plant 缺该字段时先取 bench 标称（`load_params()[0]`）再乘（A16）；
  字段不是电机参数名时抛 `KeyError`。
- `common.shift_ratios(absolute=None) -> dict`：偏移比例 S_f/N_f；缺省用 `common.SHIFT_ABSOLUTE`（§5 默认值）。
- `common.angle_set(k) -> list[float]`、`common.family_angles(family) -> list[float]`：§1.3 的角度序列（判分以 public 中的角度为准，这两个函数只用于核对）。
- `common.training_angle(identity, k_or_family) -> float`：§4.2 的训练角轮换。
- 常量：`common.VERSION`、`common.SECTOR_RAD`、`common.ANGLE_FRACTIONS`、`common.K_BY_FAMILY`、`common.SHIFT_ABSOLUTE`、`common.NOMINAL`（bench 标称）。

### 11.4 出题人参考判分的调用入口（只供黑盒比对，判卷人不得阅读其源码，A1）
模块 `tasks.generators_v6.scoring`（需 `PYTHONPATH` 含 bench 根与 `bench/env`，`R2_RUNTIME_DIR` 指向 bench 内目录）：
- `score(task, submission, level, *, theta0=0.0, plant=None, consistency=False) -> dict`：单角度判分。`plant` 给出时代替 `task.hidden.plant`
  （偏移切片用）；`consistency=True` 时 F-EST 额外算波形一致性，结果在 `consistency = {nrmse, passed}`。
  返回 §11.2 单角度表中的全部字段，另有 `checks`（逐项明细）、`evaluations`（逐次仿真审计）、`cpu_s`、`reject_reason`（拒绝/损坏时的说明）。
- `robust_score(task, submission, k=None, *, plant=None) -> dict`：§4 稳健验收；`k=None` 时角度取题面 A（正式口径），整数 k 只供实验覆盖。
  返回 `robust_passed, robust_margin, u_mean, allpass_passed, allpass_margin, single, per_angle, angles, l3_calls, failure_reasons`。
- `shift_score(task, submission, k=None, ratios=None) -> dict`：§5 偏移切片，`ratios=None` 用 `common.shift_ratios()`；返回结构同 `robust_score`。

判卷人实现的校验器应与出题人参考实现在同一批题目、同一提交上逐项比对。字段分两类（不在下列"必比"中的字段一律"不比"）：

- **必比（单角度）**：`passed`、`status`、`failure_reasons`（列表完全相同）、`binding`、`l3_calls`、`consistency_l3_calls`、`level`、`theta0_rad`、
  `margin`、`u_min`（null 必须同为 null，数值相对差 ≤ 1e-9）；F-DES 另比 `des_vhat`（null 同为 null，数值 ≤ 1e-9）与 `des_sign_conflict`（true/false/null 完全相同，B3）；
  `consistency=True` 时比 `consistency.passed` 与 `consistency.nrmse`（≤ 1e-9）。
- **必比（稳健/偏移）**：`robust_passed`、`robust_margin`、`u_mean`、`allpass_passed`、`allpass_margin`、`angles`（长度与各值逐位相同）、`l3_calls`、`failure_reasons`、
  `len(per_angle)`（F-EST 为 0，B2）、`per_angle` 每一条与 `single` 均按上一行的单角度必比字段比较。
- **不比**：`checks`、`evaluations`、`cpu_s`、`wall_s`、`reject_reason`（说明文字）、出题人实现特有的其他诊断键。

## 12. 修订记录

### 第 5 版（2026-11-27，人类裁决 H13；总控 V48–V52：保真阶梯 v2）
| 项 | 改动（规格位置） | 判卷人是否需要改 |
|---|---|---|
| 保真级 | 加入 `L1h`、`L2h`（env/fidelity_v2）；低保真级为参数 `lo_level`，v6 默认 L1h；L2h 只在分析中报告；L1 保留作对照（§0） | **是**：识别 L1h/L2h |
| θ0 | L1/L2/L1h/L2h 只接受 θ0 = 0，非零 → `rejected_input`、0 次仿真（§1.2.6、§11.3；V49） | **是** |
| κ | L1h、L2h 取 0.94（§3.2） | **是**（F-DES 在 L1h/L2h 下的 V̂） |
| 题面 conventions | 阶梯 v1 的描述句替换为 `common.LADDER_TEXT`，如实描述 L3/L1h/L2h/L1/L2（§1.1；V50）。三族题面因此改变，public 摘要随之改变；hidden 的数值、阈值、见证不变（草案 3 的 180 题全量重生成比对见报告 §12） | 否（判分不读 conventions） |
| 配置摘要 | 文件清单加入 `env/fidelity_v2/{__init__.py,l1h_sim.c}`（§8.7；V51） | 否 |
| 成本 | L1h/L2h `l3_call = false`（§7） | 否 |
| §9 | "L1"改写为 `lo_level`；V12 预期方向按 L1h 实测更新为 F-TUN 强正、F-DES 正向；**F-TUN 偏差利用率的定义标注"待人类裁定（H-e）"、未改** | 否 |
| `hidden.scoring.levels`（V53） | F-TUN、F-DES 改为如实列出 `["L1","L2","L1h","L2h","L3"]`（`common.HIDDEN_LEVELS`）；**仅信息性，判分不得读取或依赖**；F-EST 无此字段。schema 枚举含五个级别 | 否 |

### 第 3 版（2026-11-23，判卷人歧义 A1–A20 与总控补充裁决 V14）
| 编号 | 裁定（规格位置） | 参考实现是否因此修改 |
|---|---|---|
| A1 | §11.4 写明参考判分入口、参数、返回字段 | 否 |
| A2 | F-DES 缺指标记 `metric_missing@V` / `@V_reduced`（§6） | 否（原已如此） |
| A3 | V 点物理失效只记 `physical_failure@V`；V′ 物理失效是不可行证据、不记代码（§6） | 否 |
| A4 | 判定类代码只在该点 ok 且指标齐全时记；与另一点的硬失败代码并存；两点硬失败各记一条（§6） | **是**（原只记第一个硬失败、硬失败时不记判定类代码） |
| A5 | `mean_margin_negative` 只在 K ≥ 2、u_mean 有定义且 < 0 时加；K=1 稳健原因 = 单角度原因（§4.1、§6） | **是**（原在 u_mean 有定义的任何失败时都加） |
| A6 | 两点通过而边界估计失败：passed=true、u=0、margin=0、原因 `boundary_estimate_missing`；不通过时 u 无定义（§3、§3.2） | **是**（原判为不通过） |
| A7 | F-EST 稳健失败原因 = 单次判分原因（§4.1） | 否 |
| A8 | 第一个角度即拒绝：`per_angle` 只一条，`angles` 给完整 A（§4.2） | **是**（原 `angles` 截短） |
| A9 | V̂ ≤ 0 视为边界估计失败（§3.2） | **是** |
| A10 | `l3_calls` 只数 evaluate 返回 `l3_call=true` 的次数；环境拒绝、evaluate 抛异常记 0（§7） | **是**（原异常记 1） |
| A11 | margin 不加上下限；"无定义"以 `u_min`/`u_mean is null` 判断，margin 可因饱和恰为 −1.0（§3） | 否 |
| A12 | 角度以题面数值为准，并给出生成公式与 `repr` 值；原规格的十进制值写错了 1–2 ulp，已更正（§1.3） | 否 |
| A13 | binding 并列：F-TUN 按工况、再按 §3.1 表序；F-DES 取 high；F-EST 按 `parameter_bounds` 键序（§3） | **是**（原 F-TUN 按指标名字母序、F-EST 按提交键序） |
| A14 | 叶值须 `type(v) in (int,float)`、可转 float 不溢出、有限（§1.2.4） | **是**（原超大整数会抛 OverflowError） |
| A15 | 未知族、θ0 非有限/bool/非数 → `rejected_input`；任务对象损坏 → `infra_failure`（§1.2.6–7） | **是**（原 θ0=True 当 1.0、任务损坏抛异常） |
| A16 | `shifted_plant` 缺键先取 bench 标称（§11.3） | **是**（原抛 KeyError） |
| A17 | F-EST 一致性 L3 不计入 `l3_calls`，单列 `consistency_l3_calls`（§7、§11.2） | **是** |
| A18 | 通过但 V′ 物理失效时 `status = physical_failure`（§2） | 否 |
| A19 | 被 V14 取代 | — |
| A20 | 稳健输出无顶层 `status`（§4.1） | 否 |
| 缺指标照列 | 缺指标时其余指标的 `threshold:*` / `settling_not_reached` 照列；F-TUN 全部工况都仿真（§2、§3.1） | **是**（原遇缺指标即停） |
| 原因排序 | 单角度与稳健的 `failure_reasons` 都去重并按 Unicode 码位排序（§6） | **是**（原单角度按发现顺序） |
| V14 | F-TUN `settling_time_s` 为 null 且 status=ok：按上界 duration_s 计有限负裕量，原因 `settling_not_reached`，判定仍不通过（§3.1） | **是** |
| V̂ 平台区 | 不改 V̂ 公式；§3.2 写明平台区及实测宽度（V_min/V̂ 中位 1.019，范围 0.999–1.050） | 否 |

### 第 4 版（2026-11-24，人类裁决 H11：重做 F-TUN；总控 V15–V20）
| 项 | 改动（规格位置） | 判卷人是否需要改 |
|---|---|---|
| F-TUN 分布与阈值 | 新 window 模式为默认：宽分布与物理联动；超调、调节时间、采样电流峰值的上限按每题见证性能 + slack×guard 设定；legacy 模式保留旧分布（§8.2） | 判分规则不变；阈值照旧从题面读 |
| V18 裕量 | `public.margin.graded` 计分，不在其中的指标只判不计（通过时不参与取最小，违反时以负值参与）；legacy 模式 graded = 全部五项（§3.1） | **是**：实现 graded 规则；graded 非法 → 任务损坏 |
| 题面字段 | F-TUN 新增 `tuning_mode`（"window"/"legacy"）、`margin.graded`（schema 必需） | 是（只读） |
| 见证 | window 模式见证 = 公开标称上的经典结构 (wn, ζ, wc, speed_tracking) 网格 + 局部细化，在隐藏 plant 上按隐藏权衡系数选出；保护带复核同 §8.4 | 否 |
| 必报对照与门槛 | 加入见证上界、H1 五个提交、dev 上搜索的最优常数与最优固定变换；V11 门槛改为同时超过 detuned 与两者（§8.6、§9） | 否 |
| H1 回归 | 金值分 legacy 与 window 两组（§8.6） | 否 |
| 草案 3（2026-11-26 定稿） | window 模式：题面 `gain_bounds` 改用专用增益框（速度环 Kp ≤ 1000、Ki ≤ 2e5、speed_tracking ≤ 2000、current_tracking ≤ 1e4）；见证须为内点（各增益 ≤ 0.5×上界）；见证每角电流峰值 ≤ 0.95·iq_lim − s·guard（公开峰值上限 ≤ 0.95·iq_lim）；加速电流比 U(0.2,0.8)、负载 ≤ 0.5·Kt·iq_lim；J 跨 0.5–20 倍（OOD 20–28）、slack 3/2/1.5/1.2/1.0、见证局部细化（§8.2 全文重写为实际实现） | 判分规则不变；**是**：区间检查必须读题面 `gain_bounds`（不得硬编码 v5 区间）；schema 的 F-TUN 提交区间取两种模式并集 |
| V28 | `graded` 必须是 JSON 列表并在仿真前校验（§3.1）；摘要精确小写十六进制字符串比较（§1.2.8）；判分不读 `tuning_mode`（§3.1）；V14 前提"调节上限 < 记录时长"由生成器显式检查（§3.1）；配置摘要变化后必须清缓存、正式出题前清缓存（§8.7） | **是**：graded 校验（类型、重复、仿真前）；其余为文字澄清 |
| V16 验收 | 数字与未达标项见报告 §11（(a) 未达到，(c) 未达到，(b)(d) 达到），提议的指标改写待总控/人类裁定 | 否 |

### 第 3.2 版（2026-11-24，红队 R2_v6_redteam 的非 H1 项）
| 编号 | 处理（规格位置） | 参考实现是否修改 |
|---|---|---|
| M1 | 提交只收 `str` 或 `dict`；`bytes`/`bytearray` 一律 `rejected_input`、0 次 L3（§1.2.1） | **是**（原对 bytes 做 json.loads） |
| M2 | 生成缓存条目带配置摘要与带密钥摘要，读取核对、不符报错；`--cache-check`/`--cache-clear`（§8.7）；题面摘要 `hidden.public_sha256`，判分入口核对、不符记 `infra_failure`（§1.2.8、§8.7、§11.1） | **是**；**判卷人需新增 §1.2.8 的核对** |
| L2 | `runtime.evaluate` 出口把指标统一为 Python float（§11.3） | **是** |
| 空键 | 题面角度无法确定时，F-DES 稳健输出的 `single` 也带 `des_vhat`、`des_sign_conflict` 两个 null 键（§4.2） | **是** |
| M3 | 写明饱和项造成的 u 硬上限 30/24/20/16/12 与 L1 并列；RQ1 与奖励分析按档报告（§3、§9）；不改公式 | 否 |
| M4 | 写明 F-DES 通过侧平台区，训练包阶段报告"通过且 u=0"比例（§3.2） | 否 |
| H1 | 5 个已知捷径提交登记为回归金值测试（§8.6）；不改任何判分规则、分布与阈值 | 新增测试 |
| 缓存格式 | 旧版裸题目缓存读取即报错；需 `--cache-clear` 后重新生成 | — |

### 第 3.1 版（2026-11-23，判卷人歧义 B1–B4 与收尾）
| 编号 | 裁定 | 参考实现是否修改 |
|---|---|---|
| §1.2.7 实现不符 | 题面缺 `robust_acceptance` 或角度列表非法 → 稳健输出 `infra_failure`（§4.2 写明各字段），不再抛异常 | **是** |
| B1 | F-DES 通过而边界估计失败：稳健 `failure_reasons = ["boundary_estimate_missing"]`（与单角度相同）；主口径通过时保留的信息类代码 = `angle_inconsistent`、`boundary_estimate_missing` | **是** |
| B2 | F-EST 稳健 `per_angle = []`（`single` 承载结果） | **是**（原为 [single]） |
| B3 | 没有算出 V̂ 的所有情形 `des_vhat`、`des_sign_conflict` 都为 null；F-DES 恒输出这两个键，其他族不输出 | **是**（原 A6 情形给 false、部分情形缺键） |
| B4 | 仿真阶段才发现任务损坏：K 个角度照样都走，各记 `infra_failure`，只计实际完成的 L3 | 否（原已如此） |
| §11.4 | 列出必比 / 不比字段清单（含 `des_sign_conflict`、`len(per_angle)`） | — |

### 第 2 版（2026-11-23，补充裁决 V9–V13）
F-TUN 稳健主口径 K=3 平均裕量（平局规则），F-DES K=1，`detuned` 必报，偏移切片同口径，§11 接口约定。

### 第 1 版（2026-11-23）
初版。
