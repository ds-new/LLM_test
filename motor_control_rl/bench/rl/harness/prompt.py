"""提示模板：仅接受 public，不接受完整可信任务。

v3（D7）：写明最终按 L3 验收及 L3 控制器细节；允许先写推理，最终答案为回复中唯一的 ```json 代码块。
L3_DETAILS 中每个数值都对照 vendor C 源码/配置逐项核对，出处见 CHANGELOG_PHASE1_harness.md 的核对表。
这些都是所有题目共用的控制器/逆变器常数，不含任何题目的隐藏量或种子。
v3.1（复核 F13）：解析规则不变（parse-v3），只在作答格式说明里写清容易踩的三点——围栏独占一行、信息串只写 json、
不要缩进（另含闭合围栏后不跟文字、不用 ~~~）。
"""
import json

TEMPLATE_VERSION = "r2-single-turn-v3.1"

L3_DETAILS = (
    "最终按 L3 验收（C 开关级 SIL 仿真，非平均模型）。L3 控制器细节（所有题目相同）：\n"
    "1. 10 kHz 中心对齐 SVPWM，三相互补开关，死区=scenario.deadtime_s（1 µs，开通延迟，死区内按电流方向二极管续流）。\n"
    "2. 每 100 µs 周期在 50 µs 处采样电流/编码器角/母线电压，算出的电压在下一周期起点（采样后 50 µs）生效并保持一个周期；"
    "电压角前推 ω̂e·Ts（1 个周期，Ts=100 µs）。\n"
    "3. 量化：电流 ADC 12 位 ±40 A（步长 40/2048 A），母线 ADC 12 位 0–600 V（步长 600/4095 V），编码器 16384 计数/机械转；控制器用 float32。\n"
    "4. 速度环每 10 个电流周期（1 ms）执行一次，用估计速度：ω_diff=1 ms 编码器角差分（机械 rad/s），ω̂←ω̂+0.25·(ω_diff−ω̂)；"
    "iq*=clip(kp_speed·e+zω, ±iq_reference_limit_a)，e=ω*−ω̂，zω+=1 ms·(ki_speed·e+speed_tracking·(iq*限幅后−限幅前))。\n"
    "5. 电流环每 100 µs：vd=kp_d·ed+zd−ω̂e·Lq0·iq，vq=kp_q·eq+zq+ω̂e·(Ld0·id+ψf0)，ω̂e=4ω̂，ed=id*−id（id*=0，除非 excitation 另给），eq=iq*−iq；"
    "前馈解耦用控制器内置标称参数 Ld0=2.814 mH、Lq0=2.793 mH、ψf0=0.2925 Wb，不随题面电机改变。\n"
    "6. 电压矢量模超过 0.94·Vdc_meas/√3（Vdc_meas 为量化后母线电压）时等比缩放；z+=Ts·(ki_current·e+current_tracking·(v限幅后−v限幅前))，d/q 共用增益。"
)

OUTPUT_RULES = (
    "作答格式：可先写推理与计算；最终答案必须是回复中唯一的一个 ```json 代码块（```json 与 ``` 各独占一行），"
    "块内只有一个 JSON 对象，叶值为有限数值，字段与范围满足题面（题面“仅输出一个 JSON”即指此代码块）。"
    "0 个或 ≥2 个 json 代码块、未闭合或回复被截断均判格式错误（零分）；代码块外文字不参与判分。不要提交代码。"
    "格式细节（不满足同样判格式错误）：开头围栏行与结尾围栏行都独占一行；开头围栏的信息串只写 json（不要写 json title=… 等，"
    "不要用 ~~~）；结尾 ``` 其后不要跟文字；两行围栏都不要缩进（不要用 Tab 或 4 个及以上空格）。"
)


def render_prompt(public):
    if not isinstance(public, dict) or "hidden" in public or "public" in public:
        raise ValueError("只能传入 public")
    def check(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if "seed" in key.lower() or key == "hidden":
                    raise ValueError("public 不得含种子或隐藏答案")
                check(item)
        elif isinstance(value, list):
            for item in value:
                check(item)
    check(public)
    body = json.dumps(public, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return [
        {"role": "system", "content": f"模板 {TEMPLATE_VERSION}。你是电机驱动工程师。依据公开题面求解；提交必须满足题面字段和数值闭区间。\n" + L3_DETAILS},
        {"role": "user", "content": "公开题面 JSON 全文：\n" + body + "\n" + OUTPUT_RULES},
    ]
