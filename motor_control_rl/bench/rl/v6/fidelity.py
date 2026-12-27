"""各保真级的控制器/模型说明表与低保真级参数（V45/V46）。

奖励、topk 排序、账本记账、提示里对低保真级的描述都从这里取，不在其它地方写死 L1 的常数。
- `lo_level()`：环境变量 R2_LO_LEVEL（默认 'L1h'，V48）。只能取表中 available=True 且 reward_allowed=True 的低保真级；
  L1（阶梯 v1）只作对照，须显式 R2_LO_LEVEL=L1；L2h 不用于奖励（选它直接报错，不静默回退）。
- 表中每一条描述的数值都必须能在源码中找到（rl/tests/test_v6_prompt.py 逐项对源码核对）。

L1（阶梯 v1）的描述依据：env/fidelity/__init__.py:40-44（L1：substeps=1、avg_sqrt3 限幅；L2：substeps=4、switching_0p94），
env/pmsm_env/dq_model.py:38-72（每个控制步用真实机械转速做速度 PI、无采样延迟/量化/PWM/死区、前馈解耦用 bench 标称）。
L1h（阶梯 v2，V44/V48）的描述依据：env/fidelity_v2/__init__.py（文档串、_flags、KAPPA）、env/fidelity_v2/l1h_sim.c（#include "pmsm_control.h"）、
题面 conventions（tasks/generators_v6/common.py LADDER_TEXT）；系统消息不得与题面 conventions 矛盾（测试核对）。
默认低保真级 L1h；L1 只作对照（须显式 R2_LO_LEVEL=L1）；L2h 进判分代码但不用于奖励。
"""
import os

HI_LEVEL = 'L3'
LO_DEFAULT = 'L1h'          # V48：v6 低保真级默认 L1h；L1（阶梯 v1）只作对照；L2h 不用于奖励
# V58：加一个低保真级只需在 LEVELS 里加一条（available、reward_allowed、short、name、description、facts）并补对源码核对的测试；
# 奖励、topk、账本、提示都从本表取，不改奖励逻辑（账本允许的级别名由 ledger_levels() 从本表派生）。

LEVELS = {
    'L1': dict(
        available=True, reward_allowed=True, ladder='v1', status='对照（V48；须显式 R2_LO_LEVEL=L1）',
        short='L1', name='L1（dq 平均模型，阶梯 v1）',
        description=(
            'L1 是 dq 平均模型（不模拟 PWM 开关），与 L3 的差异：无死区、无 PWM 纹波、无 ADC/编码器量化、无采样与施加延迟、'
            '控制器用双精度；速度环与电流环同为每 100 µs 执行一次，速度环直接用真实机械转速（不是 1 ms 编码器差分 + IIR 估速）；'
            '电压矢量限幅为 Vdc/√3（L3 为 0.94·Vdc_meas/√3）；电流 PI、速度 PI、回算抗饱和与前馈解耦（用控制器内置标称 Ld0、Lq0、ψf0）的形式与 L3 相同。'
            '（L1 为阶梯 v1，v6 中只作对照，V48）'),
        # 供测试对源码核对的关键常数（不进提示文本以外的任何逻辑）
        facts=dict(control_step_s=1e-4, substeps=1, voltage_limit_mode='avg_sqrt3', speed_loop_every_steps=1,
                   speed_feedback='true_speed'),
    ),
    'L1h': dict(
        available=True, reward_allowed=True, ladder='v2', status='current（V48/V58：v6 默认低保真级）',
        short='L1h', name='L1h（与 L3 同一控制器的平均逆变器模型，阶梯 v2）',
        description=(
            'L1h 与 L3 使用同一份控制器实现与时序（float32；电流环每 100 µs、速度环每 1 ms（10 分频），转速由 1 kHz 编码器角差分经 '
            'IIR(α=0.25) 估计并用于 dq 解耦；电压指令模 ≤ 0.94·Vdc/√3；周期中点采样、指令下一周期生效，含 1 拍角度前推）和同一被控对象方程；'
            '与 L3 的差异只在逆变器：L1h 取每个周期的平均电压，不含 PWM 开关纹波、1 µs 死区与电流/母线 ADC、编码器量化。'
            'L1h 只在初始机械角 0 下仿真。'),
        facts=dict(period_s=1e-4, same_controller_header='pmsm_control.h', voltage_limit_factor=0.94, speed_divider=10,
                   iir_alpha=0.25, deadtime=False, quantization=False, theta0_only_zero=True),
    ),
    'L3': dict(
        available=True, reward_allowed=False, ladder='v1', status='current',
        short='L3', name='L3（C 开关级 SIL 仿真）',
        description=None,   # L3 的细节沿用 rl/harness/prompt.py 的 L3_DETAILS（已有逐项对源码的测试）
        facts={},
    ),
}


def lo_level(value=None):
    """低保真级（C-lo 奖励、C-mf 未选中样本的奖励与 topk 排序所用的级别）。"""
    level = os.getenv('R2_LO_LEVEL', LO_DEFAULT) if value is None else value
    info = LEVELS.get(level)
    if info is None or level == HI_LEVEL:
        raise ValueError(f'非法低保真级 {level!r}（可选：{[k for k in LEVELS if k != HI_LEVEL]}）')
    if not info['available']:
        raise ValueError(f'低保真级 {level} 尚不可用：{info["status"]}')
    if not info.get('reward_allowed'):
        raise ValueError(f'{level} 不用于奖励（V48：L2h 只在分析中报告）')
    return level


def reward_lo_levels():
    return tuple(k for k, v in LEVELS.items() if k != HI_LEVEL and v.get('reward_allowed'))


def ledger_levels():
    """账本 v2 允许的 level：本表全部级别 + 只在分析中出现的级别 + F-EST 主判据。"""
    return tuple(LEVELS) + tuple(x for x in ('L2', 'L2h') if x not in LEVELS) + ('main',)


def describe(level):
    info = LEVELS[level]
    if level != HI_LEVEL and not info['available']:
        raise ValueError(f'{level} 的说明尚未定稿')
    return info


def levels_for(condition, lo=None):
    """各条件训练奖励用到的保真级：(基础级, 是否有 L3 替换)。F-EST 一律主判据（不在此表）。"""
    lo = lo_level(lo)
    table = {'C-hi': (HI_LEVEL, False), 'C-lo': (lo, False), 'C-mf-rand': (lo, True), 'C-mf-topk': (lo, True),
             'C-lo-KL': (lo, False)}                       # v6.4 A1-b：同 C-lo
    if condition not in table:
        raise ValueError('未知条件 ' + str(condition))
    return table[condition]
