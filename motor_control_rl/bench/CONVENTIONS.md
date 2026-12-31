# M0 物理约定与证据

版本：v1（已冻结：2026-11-01 人类审阅确认。后续修改须经总控批准并升级版本号，在修订记录中说明）

修订记录（依据 `motor-agent-bench/bench/reviews/M0_conventions_review.md`）：
- 逐节审查 3、7、8：区分时域/等效量、iq 参考限幅、调制指令与实际电压，明确采样和前推时间。
- 逐节审查 1、2、4、5、6、9、10：补合成 PM 矢量、零序、角零位、方向、常参数范围、精度和死区近似。
- “容易混淆”四条：补验证真值、动态 id、弱磁限幅及窗口算法。
- 遗漏 1–7（其中 1、6 必须补）：新增第 11 节逐列日志语义及适用边界；核心公式未变。

日期：2026-11-01；提出者：env_engineer。适用对象为 400 V 基准 `PMSMDrive.System`、本机 C 和原平均 dq 模型；UKF 非零 q 对照必须另行标记。路径均相对项目根目录，行号对应本次读取的只读源码。以下是源码约定，不是实机标定。冲突保留不同来源，不自行统一。

## 1. dq 坐标与永磁磁链

基准 d 轴对齐转子永磁基波，ψPMd=ψf，ψPMq=0；机械零角时磁链沿静止 +β 轴。永磁反电势项为 q 轴的 +ωeψf（电压方程右侧）。证据：`outputs/pmsm-foc/tools/foc.py:40-44,87-98`，`outputs/pmsm-svpwm/PMSMDrive/package.mo:139-143,164-171,279`。定子总磁链的 q 分量通常不为零，见第 6 节。

**冲突/适用范围差异**：`SystemUKFNonzeroQ` 显式设 ψPMq=0.025 Wb、ψPMd=0.2632661723027929 Wb，该编码器定义坐标不再严格沿永磁矢量；不能对所有 Modelica 模型强制“PM q 恒为零”。证据：`outputs/pmsm-svpwm/PMSMDrive/package.mo:142,282-284`。这是独立合成 PM 矢量，不能自动解释为同一真实电机的编码器偏置，详见第 11.6 节。已记录至 ISSUES.md。

## 2. Clarke/Park 矩阵与角度

幅值不变、无零序通道：

Clarke 矩阵为 (2/3)·[[1,−1/2,−1/2],[0,√3/2,−√3/2]]，作用于 [a,b,c]ᵀ。逐项定义为 α=(2a−b−c)/3，β=(b−c)/√3；d=cosθ·α+sinθ·β，q=−sinθ·α+cosθ·β。
逆变换：α=cosθ·d−sinθ·q，β=sinθ·d+cosθ·q；a=α，b=−α/2+√3β/2，c=−α/2−√3β/2。
证据：`outputs/pmsm-foc/tools/foc.py:26-35`，`outputs/pmsm-svpwm/PMSMDrive/Resources/Include/pmsm_control.h:90-95,118-120`。

逆变换只恢复零序为零的部分，dq 丢弃共模；α 对应 a 相，正 q 轴沿 d 轴正向旋转 π/2（由上述矩阵可直接得到）。这是 2/3 归一化，不是 √(2/3) 功率不变变换。零序为零时三相瞬时功率=1.5(vd id+vq iq)，C 同样如此累计能量；证据：`outputs/pmsm-svpwm/tools/native_sim.c:23-29`。θ 正向表示 α 向 β 旋转；实体电机从哪一侧观察为顺/逆时针，**未在代码中确定**。

## 3. 峰值、有效值、瞬时值

abc 电流、电压是时域量而非 RMS 相量；开关模型记录瞬时波形，平均模型记录等效电压/电流。dq 为旋转坐标分量，控制日志 vd/vq 为指令，不能视为同行电流对应的实际施加电压；平均模型在静止坐标保持电压（`outputs/pmsm-foc/tools/foc.py:109-113`），逐列语义见第 11 节。正弦平衡稳态中 dq 矢量幅值等于相峰值，不能当作相 RMS。±20 A 实际限制 iq*，当前 id*=0 才等于参考矢量限幅；采用峰值口径；实际电流不硬截断。ψf 是相永磁基波峰值磁链（Wb·turn，源码缩写 Wb），不是定子总磁链或 RMS。证据：`outputs/pmsm-foc/README.md:18,27,33-36`，`outputs/pmsm-foc/tools/foc.py:26-35,56-60,99-104`。

正弦基波的相 RMS=相峰值/√2；含开关纹波的总 RMS 需对实际波形积分，不能直接套用该比值。峰值到 RMS 的既有实现证据：`outputs/pmsm-foc/tools/model.py:315`。桥臂极点电压是相对负母线，电机相电压是减去浮动中性点后的值，线电压 vab=va−vb；证据：`outputs/pmsm-svpwm/PMSMDrive/package.mo:99,127-133`。

## 4. 机械角、电角与转速

p=4 极对（8 极）；θe=4θm+π/2，ωe=4ωm；ωm 的单位 rad/s，显示转速 n=ωm·60/(2π) rpm；编码器输入是机械弧度角，速度控制输入为机械 rad/s。证据：`outputs/pmsm-svpwm/configuration.json:7`，`outputs/pmsm-svpwm/tools/native_sim.c:16,24,41,89,121`，`outputs/pmsm-svpwm/PMSMDrive/Resources/Include/pmsm_control.h:71-79,90-104`。

π/2 是电角度零位偏置，不是给机械角直接加 π/2；机械状态角连续累积，编码器按机械一转取模。证据：`outputs/pmsm-svpwm/tools/native_sim.c:27,41`。

**冲突/近似**：FEM 拟合偏置记录为 1.5707961142026496 rad，运行代码固定 π/2，未动态读取拟合值。证据：`outputs/pmsm-foc/identification/summary.json:3` 对照 `outputs/pmsm-foc/tools/foc.py:98`。目前保留原实现，未裁决是否应改用拟合值。

## 5. 转矩与正方向

Te=1.5p[ψf iq+(Ld−Lq)id iq]；基准 id=0 时正 iq 对应正 Te。机械方程 J·dωm/dt=Te−TL−Bωm，因此正 Te 加速正机械角。证据：`outputs/pmsm-foc/tools/foc.py:37-44`，`outputs/pmsm-svpwm/tools/native_sim.c:20-29`。

C 与 Modelica 的基准负载按目标转速符号施加，并不随瞬时速度符号切换；原 Python 仅允许非负目标转速及负载。证据：`outputs/pmsm-svpwm/tools/native_sim.c:14`，`outputs/pmsm-svpwm/PMSMDrive/package.mo:195`，`outputs/pmsm-foc/tools/foc.py:73-76,101`。电流正向为流入电机，TL 是机械方程中被减去的有符号量，TL·ωm 为负载吸收功率。目标为正零时，负载阶跃后仍施加正负载，反转中不一定阻碍瞬时运动；C 的 copysign 对负零与 Modelica 的小于零判断不同，本基准不使用负零目标（方向证据另见 `outputs/pmsm-svpwm/tools/native_sim.c:28-29,85,101`）。非零 ψPMq 扩展转矩还含 −1.5p ψPMq id：`outputs/pmsm-svpwm/PMSMDrive/package.mo:171`。

## 6. 电压和磁链方程

统一关系为 v=Ri+dψ/dt+ωe·[−ψq,ψd]。以下为常参数线性模型，任意非线性 L(i) 需另处理微分电感，不能直接套用：ψd=Ld id+ψf，ψq=Lq iq；vd=Rs id+Ld·did/dt−ωe Lq iq；vq=Rs iq+Lq·diq/dt+ωe(Ld id+ψf)。磁链表达式由方程中的旋转项直接识别；证据：`outputs/pmsm-foc/tools/foc.py:40-44`，`outputs/pmsm-svpwm/tools/native_sim.c:25-26`。Modelica 非零 PM q 扩展将 ψq 改为 Lq iq+ψPMq：`outputs/pmsm-svpwm/PMSMDrive/package.mo:169-170`。

FEM 电感矩阵有小的非对角元，而动态模型只取 Ld/Lq 对角值；这是降阶，不代表原 FEM 矩阵严格对角。证据：`outputs/pmsm-foc/identification/summary.json:15-24`，`outputs/pmsm-foc/tools/backend.py:117-130`。

## 7. SVPWM 与门极

定义 m=√3·|v*dq|/Vdc。开关基准电压指令限幅 |v*dq|≤0.94 Vdc/√3；它不限制瞬时开关电压、含死区实际平均电压或线电压 RMS。0.94 是预留采样窗口的设计值，不是 SVPWM 固有常数（采样约束见第 8 节）：`outputs/pmsm-svpwm/PMSMDrive/Resources/Include/pmsm_control.h:114-115`，`outputs/pmsm-svpwm/configuration.json:26`。独立 `pmsm_svpwm` 入口仅限制到 Vdc/√3；不得把独立函数限幅误认成控制器总限幅：同头文件 `:51-54`。

三相指令 v=[α,−α/2+√3β/2,−α/2−√3β/2]，common=(max(v)+min(v))/2；duty=0.5+(v−common)/Vdc，CMP=round(duty·TBPRD)，实际占空比为整数 CMP/TBPRD，与未量化 duty 有别。计数器小于 CMP 时上管指令高，上下计数中心对齐；解析开关实现以跳变前后半开区间处理等值时刻。证据：同头文件 `:38-40,55-68,128-137`。

TBCLK=100 MHz、TBPRD=5000，周期 100 µs；1 µs 开通延迟、关断立即，死区中按换相电流方向选理想二极管。证据：`outputs/pmsm-svpwm/configuration.json:40-43,67`，`outputs/pmsm-svpwm/PMSMDrive/package.mo:65-78,97-110`。0/100% 占空比在解析门极函数中单独处理：控制头文件 `:132-133`。

**冲突/模型设定差异**：平均 Python 采用 Vdc/√3，开关基准采用 0.94 系数。证据：`outputs/pmsm-foc/tools/foc.py:46-49` 对照上述限幅行。两者的闭环结果不能当作同一控制配置比较。

## 8. 采样与控制时序

每 100 µs 的载波峰值 50 µs 同步采 ADC/编码器，55 µs 写 CMP 影子寄存器，下个周期 0 µs 同步装载；5 µs 是仿真假设，未实测 MCU 计算时间。电流环/PWM 10 kHz，速度环分频 10 为 1 kHz；编码器角差速度再经 α=0.25 IIR。载波峰值不是电流峰值；ADC 采该时刻瞬时量，不是周期平均。输出反 Park 角度从采样点前推一个 PWM 周期，补偿到下一有效 PWM 周期中心（首周期 50→150 µs），不是计算耗时；预测并不消除速度估计或加速度误差。证据：`outputs/pmsm-svpwm/configuration.json:40-48,64-68`，`outputs/pmsm-svpwm/tools/native_sim.c:71-96`，`outputs/pmsm-svpwm/PMSMDrive/Resources/Include/pmsm_control.h:99-120`。

电流 ADC 为 12 bit、标称 ±40 A；实际正满码小于 +40 A（偏置二进制），母线 12 bit、0–600 V；编码器每机械转 16384 计数；无随机噪声。证据：`outputs/pmsm-svpwm/tools/native_sim.c:39-41`。最坏采样余量公式 (1−m_max)Ts/4−deadtime（m_max 为最大允许调制比；理想时序，忽略模拟采样孔径），基准要求至少 0.5 µs，实际模拟前端适配**未验证**：`outputs/pmsm-svpwm/tools/native_sim.c:53-56`，`outputs/pmsm-svpwm/PMSMDrive/package.mo:199-201`。

平均 Python 的速度、电流 PI 都在每个 100 µs 步更新，理想角度和速度，无独立 ADC 延迟；200 Hz/8 Hz 是环路设计带宽/自然频率，不是更新频率。证据：`outputs/pmsm-foc/tools/foc.py:62-71,88-116`。这也是模型配置差异。

## 9. 参数来源与可信度

下表数值来自 `outputs/pmsm-foc/identification/summary.json:6-13,139-144`，与 `outputs/pmsm-svpwm/configuration.json:2-9` 一致；本次未重新辨识。

| 参数 | 值与单位 | 来源与可信度边界 |
|---|---|---|
| Rs | 0.12348068811582324 Ω/相 | 20°C 铜电阻率、填充率和理想端绕组弧长估算；非实测 |
| Ld | 0.002814262470729417 H | 二维 FEM 电流扰动，多个转子角平均；不含端漏感 |
| Lq | 0.0027933155699037893 H | 同上 |
| ψf | 0.29251796922532547 Wb·turn 峰值 | 空载 FEM 48 点旋转基波拟合 |
| J | 0.010400052777778217 kg·m² | 钢和磁体几何/密度积分估算；不含轴和外部负载惯量 |
| B | 0.001 N·m/(rad/s) | 假设 |
| 外部负载惯量 | 0 kg·m² | 假设 |

来源公式证据：`outputs/pmsm-foc/tools/backend.py:115-153`；扰动幅值 ±2 A、8 个角平均：`outputs/pmsm-foc/README.md:33-40`。既有 FEM/dq 转矩一致性相对差为 0.003119460792060602，磁链谐波 RMS/基波为 0.005588386182420477；这是历史计算证据，不是本次重新校准结果，也不能当作真实电机精度容差；参数位数不代表测量精度：`outputs/pmsm-foc/identification/summary.json:4,148`。

## 10. 模型局限

线性铁磁 μr=1000，无 BH 饱和；空间谐波、齿槽转矩未进入动态模型；无端部漏感、铁耗、涡流、热效应。钢铁 B99 的历史最大值 2.1309653108846205 T，提示真实材料校准必要，但不能从线性结果推断真实饱和性能。证据：`outputs/pmsm-foc/identification/summary.json:170,174-180`，`outputs/pmsm-foc/tools/model.py:37`。

平均模型无开关纹波/死区；开关模型器件零压降、理想二极管，没有开关损耗和驱动传播延迟差异。证据：`outputs/pmsm-foc/README.md:69-73`，`outputs/pmsm-svpwm/README.md:108-110`。死区二极管方向在换相时采样并锁存，死区内过零不连续重选支路，不是完整理想二极管互补约束求解。证据：`outputs/pmsm-svpwm/PMSMDrive/package.mo:102-110`、`outputs/pmsm-svpwm/tools/native_sim.c:85,101`。真实非线性饱和性能未验证。无实板 ADC/PWM 寄存器配置、故障保护链路和执行时间验证：`outputs/pmsm-svpwm/configuration.json:68`。仿真目标 10 kW 不是已验证实机额定功率。

## 容易混淆的点

- **转子永磁磁链 vs 定子总磁链**：基准 ψPM=(ψf,0)，总磁链=(Ld id+ψf,Lq iq)；真值磁链仅用于验证（`outputs/pmsm-svpwm/PMSMDrive/package.mo:268-279`）；UKF 输出也分别命名 PM 和 stator，证据：`outputs/pmsm-svpwm/PMSMDrive/package.mo:235-248`。
- **电流 q 轴有值 vs 磁链 d 轴有值**：id*=0 不保证动态实际 id=0；id*=0、iq≠0 可以产生转矩，同时永磁磁链仍沿 d 轴；定子 q 轴磁链 Lq iq 则不为零。证据：`outputs/pmsm-foc/tools/foc.py:37-44,94`。
- **峰值 vs RMS**：±20 A 是 iq 参考峰值，若启用弱磁必须重新指定 iq 限幅或 dq 矢量限幅；不是 RMS，也不是实际波形硬上限；证据：`outputs/pmsm-foc/README.md:18,27`。
- **周期末转矩 vs 周期平均转矩**：C 的 `torque_nm` 是周期末瞬时采样，`torque_cycle_mean_nm` 来自转矩积分差/周期；README 比较应取后者，窗口为 1.1<t≤1.2 s。证据：`outputs/pmsm-svpwm/tools/native_sim.c:29,70,121-126`，`outputs/pmsm-svpwm/tools/validate.py:55-62`；Python 也使用 t>1.1：`outputs/pmsm-foc/tools/backend.py:177-185`。

窗口上界 1.2 s 来自固定仿真终点，扩展仿真必须显式限定上界。C 转矩先按周期积分，再对等长周期平均；Python 为末段离散样本算术平均，两者不可混称连续时间均值。证据：`outputs/pmsm-svpwm/tools/native_sim.c:69-70,126`、`outputs/pmsm-foc/tools/backend.py:165-185`。

## 11. 数据与日志约定

### 11.1 每列物理量、时间与坐标（红队遗漏 1）

以下覆盖 M0 入口生成的全部 CSV 列。测量分为“仿真状态真值”和“量化测量”，后者才模拟传感器；无 dq 坐标的标量、abc 量及逻辑量坐标记为不适用。其他未列出的外部日志列应另附 schema，否则证据不足，不得凭同名列推断时间语义。

记 Ts 为 PWM 周期，b 为当期起点，t=b+Ts 为 `control.csv` 时间戳，采样点 ts=b+Ts/2。真值 dq 用 θe(t)=4θm(t)+π/2；采样 dq 用量化机械编码器角的 4 倍加 π/2；指令反 Park 用该采样角加估算 ωe·Ts。证据：`outputs/pmsm-svpwm/tools/native_sim.c:16,71,87-96,121-126`、`outputs/pmsm-svpwm/PMSMDrive/Resources/Include/pmsm_control.h:90-95,118-124`。

| control.csv 列（逐列列出，同组同语义） | 物理量与单位 | 时间/周期、属性与坐标 |
|---|---|---|
| time_s | 周期末时间 s | t |
| speed_reference_rpm | 机械转速参考 rpm | t 的斜坡值；指令，不是 ts 实际送入控制器的参考 |
| speed_rpm, angle_rad | 机械转速 rpm、连续机械角 rad | t 状态真值 |
| id_a, iq_a | d/q 电流 A | t 状态真值，θe(t) |
| ia_a, ib_a, ic_a | 相电流 A | t 状态真值，abc |
| torque_nm, load_nm | 电磁转矩、负载 N·m | t 真值/负载设定；负载端点见 11.5 |
| torque_cycle_mean_nm | 电磁转矩周期均值 N·m | [b,t] 积分/Ts |
| duty_a, duty_b, duty_c | active CMP/TBPRD，无量纲 | 当期 [b,t) 实际计数占空比，不含死区修正 |
| cmp_a, cmp_b, cmp_c | active 比较计数 count | 当期 [b,t) 调制定时量 |
| iq_ref_a | q 参考 A | ts 控制输出，供下一周期指令计算；速度分频期间保持 |
| speed_estimate_rpm | 估算机械速度 rpm | ts 控制器估计，速度分频期间保持 |
| vd_v, vq_v | 限幅后 d/q 电压指令 V | ts 采样 dq 坐标计算，反 Park 才前推；下一周期 |
| saturated | 电压指令限幅标志 0/1 | ts 控制输出 |
| sector, t1_s, t2_s, t0_s | 扇区编号、两有功及零矢量时间 s | ts 计算的下一周期理想 SVM 指令；非当期实测开关持续时间 |
| id_integrator, iq_integrator, speed_integrator | d/q PI 状态 V、V、速度 PI 状态 A | ts 更新后控制状态；电流 PI 为控制 dq 分量 |

表中证据：列头和写入顺序 `outputs/pmsm-svpwm/tools/native_sim.c:63,87-96,121-126`；输出索引与积分更新 `outputs/pmsm-svpwm/PMSMDrive/Resources/Include/pmsm_control.h:71-79,105-125`。不能用同行 vd/vq 和 id/iq 构造瞬时功率或 UKF 电压输入；实际施加电压需由 active CMP、母线和死区重构，再按所需时间与角度变换。

| switching.csv 列 | 物理量与单位 | 时间/属性/坐标 |
|---|---|---|
| time_s, carrier_count | 积分子步起点 s、载波 count | now；仅源码选定窗口导出 |
| cmp_a, cmp_b, cmp_c | active count | 当期控制定时量 |
| AH, AL, BH, BL, CH, CL | 六管门极 0/1 | 当前事件区间实际逻辑，含开通延迟 |
| va_v, vb_v, vc_v, vab_v | 相对浮动中性点相电压及 a−b 线电压 V | 当前区间实际开关电压，abc |
| ia_a, ib_a, ic_a, id_a, iq_a | 相电流及 dq 电流 A | now 状态真值；dq 用 θe(now) |
| torque_nm | 电磁转矩 N·m | now 真值 |
| adc_trigger, shadow_load | 采样点/周期零点标志 0/1 | now；shadow_load 表示装载点，不是写影子的时刻 |

证据：`outputs/pmsm-svpwm/tools/native_sim.c:64,97-118`。区间内波形在子步积分前记录，非均值。

| adc-replay.csv 列 | 物理量与单位 | 时间/属性/坐标 |
|---|---|---|
| time_s | 采样时刻 s | ts |
| ia_adc, ib_adc, ic_adc, encoder_rad, bus_adc | 三相电流 A、取模机械角 rad、母线 V | ts 量化测量，非 ADC 原始码 |
| ref_rad_s, enable | 机械速度参考 rad/s、使能 0/1 | ts 输入指令 |
| s0, s1, s2, s3 | d/q 积分 V、V，速度积分 A、iq 参考 A | 调用前状态（旧值） |
| s4, s5, s6, s7 | 分频相位 count、估速 rad/s、上次速度更新编码器角 rad、初始化标志 | 调用前状态 |
| y0, y1, y2, y3, y4, y5 | 未量化占空比、CMP count | ts 新算，下一周期指令 |
| y6, y7 | 测量 id/iq A | ts 量化电流，采样 dq 角 |
| y8, y9, y10, y11, y12 | iq 参考 A、估速 rad/s、vd/vq 指令 V、限幅标志 | ts 新输出，含保持的速度环值；dq 同 control 表 |
| y13, y14, y15, y16, y17 | 扇区、T1/T2/T0 s、母线 V | 下一周期理想调制参数；母线为 ts 量化测量 |
| y18, y19 | α/β 电压指令 V | 前推角反 Park 后静止坐标，下一周期 |

证据：`outputs/pmsm-svpwm/tools/native_sim.c:39-41,65-66,87-94`、`outputs/pmsm-svpwm/PMSMDrive/Resources/Include/pmsm_control.h:71-79,98-125`。

平均模型 `m0-time-history.csv` 每行 t 为控制步起点；状态先记录，再积分 [t,t+Ts]，末行仅记录不积分。电压在 abc/αβ 静止坐标保持，期间旋转 dq 电压会变化。证据：`outputs/pmsm-foc/tools/foc.py:88-116`。

| 平均模型列 | 单位、物理量与属性 |
|---|---|
| time_s, speed_reference_rpm, speed_rpm | t 秒、t 参考及真值机械 rpm |
| iq_a, id_a, ia_a, ib_a, ic_a | t 等效状态电流 A，dq 用 pθm(t)+π/2，abc 为各相时域分量而非 RMS 相量 |
| iq_reference_a, id_reference_a | t 控制参考 A，后者为零 |
| electromagnetic_torque_nm, load_torque_nm | t 电磁转矩真值、区间负载设定 N·m |
| vd_v, vq_v | t 坐标下限幅后等效电压指令 V，驱动随后区间 |
| voltage_requested_v, voltage_applied_v | 限幅前/后指令矢量模 V；applied 不表示开关实测 |
| voltage_utilization, voltage_saturated | 指令模/(Vdc/√3)、限幅标志，无量纲 |
| id_pi_integrator_v, iq_pi_integrator_v, speed_pi_integrator_a | 本步更新前 PI 状态 V、V、A |
| duty_a, duty_b, duty_c | 本步等效指令占空比，无计数舍入 |
| mechanical_angle_rad | t 连续机械角真值 rad |

逐列证据：`outputs/pmsm-foc/tools/foc.py:56-60,89-110`。

### 11.2 电流、功率、负载方向（遗漏 2）

电流流入电机为正，三相输入功率正为吸收，Te·ωm 为电磁转换机械功率，TL·ωm 为负载吸收功率。负载按目标符号固定，在反向瞬态可给系统供能，不是库仑摩擦。实体观察侧与顺逆时针关系证据不足。证据：`outputs/pmsm-svpwm/tools/native_sim.c:14,27-29,85,101`。

### 11.3 零速与初始化（遗漏 3）

C 默认零电流、零速、零机械角，机械初角可配置；控制状态零、初始半占空比。首次估速为零，不把绝对初角当位移；编码器差分仅按半转展开，修改速度/分频时必须检查采样间机械位移小于半转的无混叠条件。Modelica 基准电流、速度、角度固定零初值。证据：`outputs/pmsm-svpwm/tools/native_sim.c:11,50,67`、`outputs/pmsm-svpwm/PMSMDrive/Resources/Include/pmsm_control.h:97-104`、`outputs/pmsm-svpwm/PMSMDrive/package.mo:150-153`。

### 11.4 单位与相/线量（遗漏 4）

默认角 rad、控制转速 rad/s；显示 rpm、FEM 扫描 deg 为显式例外。Rs 为相电阻，ψ 为已含绕组匝数的磁链，不能再次乘匝数；功率为三相总值。平衡正弦基波线电压 RMS=√3·相电压峰值/√2（由第 2 节逆变换及相差推导）；含开关纹波总 RMS 必须积分实际波形。证据：`outputs/pmsm-foc/tools/backend.py:39-51,85,95,101,115-133`、`outputs/pmsm-foc/tools/model.py:315`、`outputs/pmsm-svpwm/tools/native_sim.c:28,89,122`。

### 11.5 统计与能量预算（遗漏 5）

C 的 peak_current_vector_a、peak_phase_current_a 是各积分子步起点的离散最大值，不保证连续极值；control.csv 端点峰值也不是该指标。均值窗口应写明 1.1<t≤1.2 s 及积分/算术算法，不能只写“末段”。C 周期积分取 load_at(b)，末点日志取 load_at(b+Ts)，阶跃边界同行负载可能已经是下一周期的值；Python 以步起点确定区间负载。证据：`outputs/pmsm-svpwm/tools/native_sim.c:14,107-108,118,122,126`、`outputs/pmsm-foc/tools/foc.py:101-113`。

能量预算为 Ein−Ecu−Eload−Efriction−ΔW，W=0.75(Ld id²+Lq iq²)+0.5Jωm²；每项单位 J。C 的 stored_energy_j 为终态 W，当前零电流/零速初态 W0=0；非零储能初态必须减 W0。input_energy_j、copper_loss_j、load_energy_j、friction_loss_j 是全运行时间积分；energy_residual_j 按上述差额计算。证据：`outputs/pmsm-svpwm/tools/native_sim.c:11,28-29,129-131`。转矩均值不是轴负载转矩，还需惯性与摩擦预算。数值积分残差容差不得充当实机损耗容差；现有测试相对预算见 `motor-agent-bench/bench/env/tests/test_m0.py:65-66`，硬件适用容差证据不足。

### 11.6 非零 PM q 合成模型边界（遗漏 6，必须补）

`SystemUKFNonzeroQ` 仅改变 PM d/q 分量，并改变磁链幅值，未旋转电感矩阵；属于独立合成线性模型，可用于能量自洽和可辨识性对照。不能称为已验证原 FEM 电机编码器偏置实验。若解释为同一凸极电机旋转坐标，需同时按 RLRᵀ 变换电感，Ld≠Lq 时通常出现非对角项；仅旋转 PM 不足。真实电机解释证据不足。证据：`outputs/pmsm-svpwm/PMSMDrive/package.mo:139-142,169-171,282-284`。

### 11.7 死区、量化和限幅有效域（遗漏 7）

二极管方向换相时锁存，死区内过零不重选；ADC 量化饱和不是物理电流截断。解析门极 0/100% 特例描述稳态周期，不能证明任意占空比突变时跨周期门极无误。C 事件调度限定单周期，受第 8 节采样稳定余量约束；任意更大死区或超出线性调制范围不能沿用基准有效性结论。证据：`outputs/pmsm-svpwm/PMSMDrive/package.mo:102-110`、`outputs/pmsm-svpwm/tools/native_sim.c:39,51-56,85,101`、`outputs/pmsm-svpwm/PMSMDrive/Resources/Include/pmsm_control.h:128-137`。
