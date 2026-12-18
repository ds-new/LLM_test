# 多保真数值接口

在 bench/env 的导入路径下使用 `from fidelity import evaluate`，调用 `evaluate(plant, scenario, submission, level)`，返回可序列化 JSON 字典。默认不抛出输入、物理或基础设施失败；`strict=True` 重抛原异常供测试。仅物理输出确定；wall_s、cpu_s、cache_hit、compiled、recompiled 是运行审计信息。

- plant：None为标称；覆盖字段、合法范围沿用 validated_plant。控制器解耦参数仍是标称值，模拟参数失配。
- submission：空对象、`{"gains":{七字段子集}}`、`{"id_reference_a":数值}`，也允许二者组合。字段范围继承现有 schema；拒绝额外字段、字符串、布尔、非有限值。范围为接口保护假设，非稳定性保证。
- scenario：沿用 switching 的 vdc_v、target_speed_rpm、ramp_s、load_torque_nm、load_time_s、duration_s、deadtime_s、max_step_s，新增沿用 dq 的 iq_reference_limit_a。支持 dq 的零初值、零起点速度 ramp 和零初值负载 step 曲线别名；与标量重叠或其他曲线显式拒绝，绝不静默改工况。gains/id_reference_a 仅放 submission。共同母线范围10–600V。控制周期固定100µs。死区/max_step只影响L3。
- L0：终点速度与负载的稳态代数，含d/q交叉耦合电压及磁阻转矩。假设理想积分跟踪；电压、电流不可行时均值也为null。动态峰值、饱和占比、调节时间等不可解析，不伪造指标。不是有限时长均值的精确替代。
- L1：现有NumPy dq容器和标量RK4，substeps=1、avg_sqrt3，控制周期仍100µs。L2：substeps=4、switching_0p94。选择1子步作为可用最小设置，历史步长/模式分离实验见 runs/legacy_before_R2_M0_05/ladder_results.json 的 convergence；历史验证标称及200组，本次补充五层各50组，不作全域稳定保证。
- L3：vendor可信C事件开关模型，默认1µs死区。native.py从已有switching.py派生，复用vendor源码，增加数值id参考替换、iq限幅、plant宏及独立缓存；不接收候选源码。默认行为测试与原入口逐指标相等。未改冻结约定、原工具或outputs。

统计使用 metrics.waveform_metrics。末段窗口 `(T-min(0.1,T/2),T]`，短记录确保不早于C首个采样点；1.2s时即约定1.1–1.2s。响应指标用全记录，目标为末行参考，调节带假设为目标绝对值1%；C转矩用周期均值、峰值用控制日志采样值，饱和占比沿用全部ISR指令口径。斜坡及负载事件不是纯阶跃。正反转和零速接口可用，本次偏差覆盖正转、反转、低母线、极端增益及非零d参考；零速任务判据留给R2-M1。

CPU含当前进程和已回收子进程user+system，含编译、CSV I/O与解析，不是纯积分成本；串行测量，不适合并发进程内用rusage差分计费。缓存保存编译产物，不缓存仿真结果。C原实现把负载、时刻、斜坡、时长及增益写入生成头；所以仅变母线/目标命中缓存，仅变负载会重编译。cost冷组每次使用不同增益，且每次脚本创建独立缓存命名空间，热组预热后测量。运行产生的临时波形在提取指标后清理；原始指标逐次保留，源码/二进制缓存保留于vendor。

```sh
python env/fidelity/measure_cost.py
python env/fidelity/measure_bias.py
python -m pytest -q env/tests -p no:cacheprovider
```

两个脚本顺序执行，各自创建 `runs/<UTC运行ID>/`，含启动时源码哈希、平台、编译器版本、默认工况、缓存条件、逐次结果；完成文件设为只读，后续运行不改写。`ladder_results.json` 仅为 latest 指针，更新使用文件锁与原子替换；历史文件逐字节保留在 `runs/legacy_before_R2_M0_05/`。不要并发执行成本与偏差实验，以免争用影响成本。偏差脚本用4个独立进程，输入在父进程按固定seed生成并按序落盘；其耗时受并发争用影响，不用于成本结论。bias_raw.jsonl逐候选落盘；完整JSON包含全部候选输入、输出、耗时和缓存键。脚本无需下载依赖。OpenModelica与实机本次未重新运行；L3只是本阶梯最高级，非实机真值。

## 结果契约与迁移

### 可选轨迹返回

```python
result = evaluate(plant, scenario, submission, "L3",
                  return_series=["id_a", "iq_a", "speed_rpm", "vd_v", "vq_v"])
if result["status"] == "ok" and result["series"] is not None:
    time_s = result["series"]["time_s"]
```

关键字参数 `return_series: list[str] | None = None` 的白名单为
`id_a`、`iq_a`（A）、`speed_rpm`（机械 rpm）、`vd_v`、`vq_v`（V）。
指定列表时，结果新增 `series={"time_s": [...], <所选列>: [...]}`，各列为等长 JSON 数值数组；
`time_s`（秒）自动附带，不接受作为请求列。空列表只返回时间列；重复列合并，保持首次出现顺序。
未知列、非列表或非字符串元素返回 `rejected_input`，`series=null`，且 `l3_call=false`。
省略参数或显式传入 `None` 均不增加 `series` 字段，保留原返回结构。
L0 无动态轨迹，请求有效列时仍为 `ok`，但 `series=null`；任何非 `ok` 结果的请求轨迹也为 `null`。
`strict=True` 仍直接抛异常。

返回同一次计费仿真的原始列，不额外运行仿真，不插值、不截断、不改变指标或编译缓存键。
列表转换计入原有 wall/CPU 审计；这些时间仍是实测值，不能期望启用与关闭轨迹时完全相等。
同输入的物理数组确定；无需 seed，因为接口未新增噪声。

时间语义严格沿用 CONVENTIONS 11.1，各级采样时刻**不完全一致**：

| 级别 | `time_s` 网格 | 电流和速度 | `vd_v` / `vq_v` |
|---|---|---|---|
| L1/L2 | `0, Ts, …, T`，Ts=100 µs | 控制步起点 t 的状态真值；末行仅记录 | 在 t 的 dq 坐标计算的限幅后指令，驱动随后区间；静止 αβ 电压保持 |
| L3 | `Ts, 2Ts, …, T`，来自 control.csv | 周期末 t 的状态真值，非 ADC 测量 | 在 ts=t−Ts/2 的采样 dq 坐标计算、供下一周期使用的限幅后指令 |

L1/L2 比 L3 多初态行；正时间网格名义上重合，但原始浮点时间值不作对齐。
L3 同行电压与电流的采样时刻和坐标不同，不能相乘作为瞬时功率，也不能将电压指令当实际施加电压。
本接口返回全部控制日志，不返回 switching.csv 的局部开关子步波形。

### 汇总与计费

```text
{status: "ok" | "rejected_input" | "physical_failure" | "infra_failure",
 metrics: object | null, reason: string | null, level: "L0" | "L1" | "L2" | "L3",
 wall_s: number, cpu_s: number, compiled: bool, l3_call: bool}
```

额外保留 metadata、cache_hit、recompiled（compiled 的兼容别名）。调用方先检查 status，失败时 metrics=null；ok 只表示仿真完成，不表示任务通过。reason 为诊断文本，不应用文本匹配判分。
输入拒绝 l3_call=false；通过校验的 L3 尝试，包括编译或运行失败，l3_call=true。所有结果记录真实 wall/CPU 成本，物理失败不应被跳过。compiled 表示本次成功编译并发布；若编译本身失败则为 false，但其成本仍计入。调用次数为调用方累加 l3_call，不设隐藏全局计数。

每个缓存key使用fcntl跨进程锁，加锁后重查哈希；独立临时目录构建，文件原子替换，清单最后发布；锁等待最多60秒，I/O或子进程异常最多两次尝试，临时目录自动清理。锁文件保留以避免inode竞争。SHA校验不代替同权限恶意进程隔离。

measure_bias.passed 仅用于偏差测量的示例，不是奖励。40 A超限统计不定义电流额定值；未知峰值（含失败）单列比例，不视为电流合格。L0不可动态判定；动态模型无调节时间及非ok状态按示例未通过统计；另列status计数。所有采样范围是假设分布，不是设备安全域。
