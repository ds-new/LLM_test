"""v6 公共层：命名空间、密钥派生、种子分区、可配置判分常数。

与 v5 的关系：物理分布、标称值、约定文本沿用 v5（从冻结的 tasks.generators.common 只读导入常量）；
随机流、引用、抽样域全部换成 v6 命名空间，并在 v5 的 HMAC 之上增加一层版本子密钥派生（V6：不弱于 v5）。
"""
import hashlib
import hmac
import json
import math
import os
import random
from pathlib import Path

from tasks.generators import common as v5c  # 冻结文件，只读导入常量与密钥读取

VERSION = 'r2m1-v6'
FIELDS = list(v5c.FIELDS)
NOMINAL = dict(v5c.NOMINAL)
BOUNDS = dict(v5c.BOUNDS)
# F-TUN window 模式（第 4 版）的增益框：速度环与抗饱和增益上界放宽，使见证严格位于框内（规格 §8.2）。legacy 模式与其他族仍用 BOUNDS。
TUN_WINDOW_BOUNDS = {**BOUNDS, 'kp_speed_a_per_rad_s': [0, 1000], 'ki_speed_a_per_rad': [0, 200000], 'speed_tracking_per_s': [0, 2000],
                     'current_tracking_per_s': [0, 10000]}
SPLIT_STARTS = dict(v5c.SPLIT_STARTS)
CONVENTIONS_V5 = v5c.CONVENTIONS
assert '初始零电流/零速/零机械角。' in CONVENTIONS_V5
# 第 5 版（阶梯 v2，V50）：如实描述 v6 实际使用的保真级；逐条对应 env/fidelity_v2（L1h/L2h）与冻结 vendor 控制器/native_sim.c（L3）。
_LADDER_V1_TEXT = 'L1 指令模≤Vdc/√3，L2/L3≤0.94Vdc/√3；L3 含 1μs 死区、量化、多速率。控制周期100μs。初始零电流/零速/零机械角。'
assert _LADDER_V1_TEXT in CONVENTIONS_V5
LADDER_TEXT = ('保真级（阶梯 v2）：L3＝事件分辨的六开关逆变器仿真，含 1μs 死区、三相电流与母线 12 位 ADC、编码器量化；'
               '控制器为 float32 周期实现：电压指令模≤0.94·Vdc/√3，电流环每 100μs、速度环每 1ms（10 分频），转速由 1kHz 编码器角差分经 IIR(α=0.25) 估计并用于 dq 解耦，'
               '周期中点采样、指令下一周期生效（含 1 拍角度前推）。L1h＝与 L3 同一份控制器与时序、同一被控对象方程，逆变器取周期平均电压，不含开关纹波、死区与量化；'
               'L2h＝L1h＋平均死区电压。L1/L2（阶梯 v1，仅作对照）：L1 为理想 dq 电压、指令模≤Vdc/√3、用真实转速、控制与速度环每 100μs；L2 指令模≤0.94Vdc/√3。'
               '控制周期100μs。初始零电流/零速；L1/L2/L1h/L2h 及单角度 L3 的初始机械角为 0，L3 稳健验收另在 robust_acceptance 列出的各初始机械角下各仿真一次。')
CONVENTIONS = CONVENTIONS_V5.replace(_LADDER_V1_TEXT, LADDER_TEXT)
# 保真级（第 5 版）：L1h/L2h 为阶梯 v2（env/fidelity_v2，非冻结）；低保真级参数 lo_level，v6 默认 L1h（V48）；L2h 只在分析中报告；L1 保留作对照。
LEVELS = ('L1', 'L2', 'L3', 'L1h', 'L2h')
LO_LEVEL_DEFAULT = 'L1h'
HIDDEN_LEVELS = ['L1', 'L2', 'L1h', 'L2h', 'L3']   # hidden.scoring.levels（V53：如实列出判分支持的五个级别；仅信息性，判分不读）
THETA0_LEVELS = ('L3',)          # 只有 L3 接受非零初始角（V49）

# ---------------- 稳健验收（V2） ----------------
# 角度序列：一个 60° 电角扇区（= π/12 机械角，4 对极）内的扇区分数；前 K 个构成 K 角度集合（嵌套）。
# 第一个角度恒为 0：单角度判定 = v5 判定（逐位相同）。
SECTOR_RAD = math.pi / 12
ANGLE_FRACTIONS = (0.0, 1 / 3, 2 / 3, 1 / 6, 1 / 2, 5 / 6)
K_DEFAULT = 3
# 补充裁决 V10：各族稳健验收的角度数与主口径。
K_BY_FAMILY = {'F-TUN': 3, 'F-DES': 1, 'F-EST': 0}
AGGREGATION_BY_FAMILY = {'F-TUN': 'mean_margin', 'F-DES': 'mean_margin', 'F-EST': 'none'}


def angle_set(k=None):
    k = K_DEFAULT if k is None else k
    if type(k) is not int or not 1 <= k <= len(ANGLE_FRACTIONS):
        raise ValueError('K 必须是 1–6 的整数')
    return [f * SECTOR_RAD for f in ANGLE_FRACTIONS[:k]]


def family_angles(family):
    """该族稳健验收的固定角度集合（F-EST 为空：主判据与角度无关）。"""
    k = K_BY_FAMILY[family]
    return angle_set(k) if k else []


def training_angle(identity, k=None):
    """训练期单角度 L3 的确定性轮换：identity 为可信端样本身份字符串（如 'step|task_ref|sample_index'）。
    k 可为整数或族名（'F-TUN' → 3 个角轮换，'F-DES' → 恒为 0）。"""
    if not isinstance(identity, str) or not identity:
        raise ValueError('identity 必须是非空字符串')
    if isinstance(k, str):
        k = K_BY_FAMILY[k]
        if k == 0:
            raise ValueError('F-EST 不需要初始角')
    angles = angle_set(k)
    h = int.from_bytes(hashlib.sha256(f'{VERSION}|angle|{identity}'.encode()).digest()[:8], 'big')
    return angles[h % len(angles)]


# ---------------- 裕量分（V1）与保护带（V3） ----------------
# 每项指标的归一化尺度 = 该项保护带 g_i（单位见键名）。u_i = (阈值 − 实测)/g_i；
# 裕量分 M = tanh(min_i u_i / MARGIN_C)，严格单调、有界 (−1,1)；失败原因为物理失效/非法输入/基础设施/缺指标时 M = −1。
# 数值由设计依据实验确定，见 reports/R2_v6_design.md §3。
TUN_GUARD = {
    'overshoot_percent': 0.20,               # pp：总控 V3 建议值；≈12 角包络宽度 p85（p50 0.13、p90 0.25、p99 0.43）
    'settling_time_s': 0.015,                # s：≈包络宽度 p90（15 ms；p99 31 ms）
    'steady_state_error_rpm': 0.05,          # rpm：≈包络宽度 p90（0.042）；阈值 6.5–8.5 rpm，实际从不绑定
    'peak_sampled_current_vector_a': 0.35,   # A：≈包络宽度 p90（0.32）；阈值 25 A，实际从不绑定
    'voltage_saturation_fraction': 0.005,    # 比例：实测包络恒为 0（含 250 V 档），取 40 个 ISR 周期/8000
}
DES_GUARD = {
    'relative_voltage': 0.01,                # 相对边界电压估计 V̂ 的比例
}
MARGIN_C = 3.0          # F-TUN/F-DES tanh 尺度（保护带单位）：u=3 时 M≈0.76
EST_SCALE_C = 0.5       # F-EST tanh 尺度（容差单位）：误差为容差一半（u=0.5）时 M≈0.76，零误差 M≈0.96
GUARD_UNITS = 1.0       # 出题：参考解在 K 个角度上 min u ≥ GUARD_UNITS
MAX_ATTEMPTS = 40       # 出题重抽上限；超过即报错（generator_error），不静默放宽

# ---------------- 参数偏移评测切片（V4，只评测） ----------------
# 有限元一致的线性化值，按"相对 bench 标称"的比例作用到每题隐藏 plant；可配置（shift_ratios(absolute=...)）。
# 来源：om_skew SKEW_R7（斜一个齿距、二维多切片 N=64 近似）：ψf = fem_nonlinear_skew 空载 0.281927 Wb；
# Ld/Lq = 有限元斜槽后 0 A 增量电感（±2 A）2.025 / 2.605 mH（(0,19 A) 处 2.024 / 2.580 mH）。
SHIFT_ABSOLUTE = {'psi_f_wb': 0.28193, 'ld_h': 2.025e-3, 'lq_h': 2.605e-3}
SHIFT_ABSOLUTE_PLACEHOLDER_V6_BRIEF = {'psi_f_wb': 0.282, 'ld_h': 2.01e-3, 'lq_h': 2.62e-3}   # V6_BRIEF 原占位值（本轮基准表 C2 所用）


def shift_ratios(absolute=None):
    absolute = SHIFT_ABSOLUTE if absolute is None else absolute
    return {k: v / NOMINAL[k] for k, v in absolute.items()}


# ---------------- 密钥与随机流（V6） ----------------
def _subkey():
    """版本子密钥：HMAC(主密钥, 'r2m1-v6|subkey')。主密钥读取沿用 v5（R2_SECRET_PATH、R2_REQUIRE_SECRET、加锁、32 字节校验）。"""
    v5c.SECRET_PATH = Path(os.environ.get('R2_SECRET_PATH') or v5c.SECRET_PATH)
    return hmac.new(v5c.reference_secret(), f'{VERSION}|subkey'.encode(), hashlib.sha256).digest()


def _check(family, seed, difficulty):
    if family not in ('F-TUN', 'F-DES', 'F-EST'):
        raise ValueError('非法任务族')
    if type(seed) is not int or seed < 0 or type(difficulty) is not int or not 1 <= difficulty <= 5:
        raise ValueError('seed 必须为非负整数，difficulty 必须为1–5整数')


def reference(family, seed, difficulty):
    _check(family, seed, difficulty)
    return hmac.new(_subkey(), f'{VERSION}|{family}|{difficulty}|{seed}|ref'.encode(), hashlib.sha256).hexdigest()


def rng(family, seed, difficulty, stream, attempt=0):
    """stream ∈ {public, hidden}；attempt 为保护带重抽序号（不进入 public）。"""
    _check(family, seed, difficulty)
    if stream not in ('public', 'hidden'):
        raise ValueError('随机流必须为public或hidden')
    if type(attempt) is not int or attempt < 0:
        raise ValueError('attempt 必须为非负整数')
    msg = f'{VERSION}|{family}|{difficulty}|{seed}|{stream}|{attempt}'.encode()
    return random.Random(int(hmac.new(_subkey(), msg, hashlib.sha256).hexdigest(), 16))


def parameter_domain(seed):
    return v5c.parameter_domain(seed)


def sample_seeds(split, family, difficulty, count):
    if split not in SPLIT_STARTS or type(count) is not int or not 0 <= count <= 10**9:
        raise ValueError('非法分区或样本数')
    _check(family, 0, difficulty)
    digest = hmac.new(_subkey(), f'{VERSION}|{family}|{difficulty}|{split}|sampling'.encode(), hashlib.sha256).digest()
    r = random.Random(int.from_bytes(digest, 'big'))
    return [SPLIT_STARTS[split] + i for i in r.sample(range(10**9), count)]


def split_of(seed):
    return 'ood' if seed >= 3 * 10**9 else 'test' if seed >= 2 * 10**9 else 'dev' if seed >= 10**9 else 'train'


def canonical(x):
    """生成器返回值的规范形式：与缓存读回的对象逐字节相同（含字典键顺序 = 排序后）。
    否则首次生成（插入顺序）与读缓存（排序）对依赖键顺序的消费者（如 v5 的随机基线）不一致。"""
    return json.loads(dumps(x))


def dumps(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def cache_dir():
    base = os.environ.get('R2_CACHE_DIR')
    root = Path(base) if base else Path(__file__).resolve().parents[1] / 'hidden/r2_generated_v6'
    return root / VERSION


def base(family, d):
    return {'version': VERSION, 'family': family, 'difficulty': d, 'conventions': CONVENTIONS}


def public_digest(public):
    """题面完整性摘要（规格 §8.7）：SHA256(dumps(public)) 的十六进制。写在 hidden.public_sha256，判分入口核对。"""
    return hashlib.sha256(dumps(public).encode()).hexdigest()


def pack(public, hidden, ref):
    public['hidden_data'] = 'trusted://r2v6/' + ref
    hidden['public_sha256'] = public_digest(public)
    return {'public': public, 'hidden': hidden}
