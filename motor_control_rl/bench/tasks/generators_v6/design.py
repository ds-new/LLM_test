"""F-DES v6：v5 物理分布 + 双点边界裕量分 + K 角度稳健验收 + 保护带出题。"""
import math
from dataclasses import asdict

from pmsm_env.params import load_params

from . import common as C
from . import _guard
from .runtime import evaluate

DELTA = [.10, .10, .10, .10, .08]
LOAD = [(13, 17), (16, 20), (18, 22), (19, 23), (19, 23)]
WITNESS = [('classical', 1.0), ('cls0.97', 0.97), ('cls1.03', 1.03), ('cls0.94', 0.94), ('cls1.06', 1.06)]
REFERENCE_MODE = 'witness'
PROMPT = ('求使末段速度达到目标的最低直流母线电压。提交 {"vdc_v":数值}，范围[10,600] V。指定级别仿真：提交电压应可行，降低 delta 比例后应不可行。'
          '固定默认控制器、id*=0 A；必须考虑d/q交叉耦合。参数为数据表值，制造误差±0.1%（假设）。')


def classical_vdc(nominal, s):
    m = nominal; w = s['target_speed_rpm'] * math.pi / 30
    iq = (s['load_torque_nm'] + m['friction_nm_per_rad_s'] * w) / (6 * m['psi_f_wb'])
    vd = -4 * w * m['lq_h'] * iq; vq = m['rs_ohm'] * iq + 4 * w * m['psi_f_wb']
    return math.hypot(vd, vq) * math.sqrt(3) / .94 * 1.08


def witness_candidates(nominal, s, mode=None):
    mode = REFERENCE_MODE if mode is None else mode
    v = classical_vdc(nominal, s)
    return [(n, min(max(v * f, 10.0), 600.0)) for n, f in (WITNESS[:1] if mode == 'classical' else WITNESS)]


def _draw(seed, d, attempt):
    r = C.rng('F-DES', seed, d, 'public', attempt); h = C.rng('F-DES', seed, d, 'hidden', attempt)
    m = dict(C.NOMINAL); m.update(rs_ohm=r.uniform(.12, .18), ld_h=r.uniform(.006, .008), lq_h=r.uniform(.009, .012), psi_f_wb=r.uniform(.23, .27))
    if seed >= 3_000_000_000:
        for k in ['ld_h', 'lq_h', 'psi_f_wb', 'inertia_kgm2']:
            m[k] *= 1.30
    plant = {k: v * h.uniform(.999, 1.001) for k, v in m.items() if k in C.FIELDS}
    s = dict(target_speed_rpm=r.uniform(700, 900), ramp_s=.25, load_torque_nm=r.uniform(*LOAD[d - 1]), load_time_s=.4, duration_s=1.0,
             iq_reference_limit_a=20, deadtime_s=1e-6, max_step_s=2e-6)
    return m, plant, s


def _angles(k=None):
    return C.angle_set(k) if k is not None else C.family_angles('F-DES')


def public_fields(d, m, s, k=None):
    p = C.base('F-DES', d)
    p.update(prompt=PROMPT, nominal=m, scenario=s,
             controller_gains={kk: v for kk, v in asdict(load_params()[1]).items() if kk in C.BOUNDS},
             delta=DELTA[d - 1], submission_bounds={'vdc_v': [10, 600]},
             feasibility={'steady_state_error_fraction': .01, 'peak_sampled_current_vector_a': 30},
             margin=dict(guard=dict(C.DES_GUARD), scale_c=C.MARGIN_C,
                         formula='V̂=√3/κ×末0.1 s 指令电压模均值×max(1,|n*|/|n̄|)（高点同一次仿真；κ: L1=1, L2/L3=0.94）；'
                                 'u=min(V/V̂−1, 1−V(1−δ)/V̂)/guard.relative_voltage；通过则 u←max(u,0)，不通过则 u←min(u,0)；M=tanh(u/scale_c)；'
                                 '任一点 infra/拒绝/缺指标、高点 physical_failure、低点<10 V：M=−1'),
             robust_acceptance=dict(level='L3', initial_mechanical_angles_rad=_angles(k), aggregation='mean_margin',
                                    rule='每个初始角各做一次双点判定（每角 2 次 L3）；F-DES 默认只有初始角 0，稳健判定即单角度判定'),
             success_criteria='status=ok，末0.1s转速均值误差≤目标1%，全程采样电流矢量峰值≤30 A；降低母线后上述至少一项物理指标不满足，'
                              '基础设施失败不能作为不可行证据。最终验收在 robust_acceptance 列出的每个初始转子角下都须满足。')
    return p


def generate(seed: int, difficulty: int, *, mode=None, k=None, guard_units=None, use_cache=True):
    d = difficulty
    ref = C.reference('F-DES', seed, d)
    custom = mode is not None or k is not None or guard_units is not None
    if use_cache and not custom:
        hit = _guard.cached(ref)
        if hit is not None:
            return hit
    guard_units = C.GUARD_UNITS if guard_units is None else guard_units
    calls = 0
    for attempt in range(C.MAX_ATTEMPTS):
        m, plant, s = _draw(seed, d, attempt)
        chk = evaluate(plant, {**s, 'vdc_v': 600}, {}, 'L0')
        if chk['status'] != 'ok' or not chk['metadata']['steady_state_feasible']:
            continue
        p = public_fields(d, m, s, k)
        hidden = dict(plant=plant, scoring=dict(kind='minimum_bus_v6', levels=list(C.HIDDEN_LEVELS), delta=p['delta']))
        task = C.pack(p, hidden, ref)
        found = None
        if guard_units == 'off':   # 仅供实验：跳过保护带（不缓存）
            hidden['generation'] = dict(attempts=attempt + 1, l3_calls=0, reference_mode='off')
            hidden['physics_notes'] = '实验用：未做保护带检查。'
            return C.canonical(task)
        for name, v in witness_candidates(m, s, mode):
            ok, rec, c = _guard.reference_ok(task, {'vdc_v': v}, k, guard_units)
            calls += c
            if ok:
                found = dict(name=name, vdc_v=v, per_angle=rec); break
        if found:
            hidden['reference'] = found
            hidden['generation'] = dict(attempts=attempt + 1, l3_calls=calls, reference_mode=mode or REFERENCE_MODE,
                                        guard_units=guard_units, k=len(_angles(k)))
            hidden['physics_notes'] = '保护带：参考电压在 K 个初始角 L3 下双点判定全部通过且最紧裕量≥保护带；δ 窗口不证明全局最小。'
            if use_cache and not custom:
                _guard.store(ref, task, dict(family='F-DES', d=d, attempts=attempt + 1, l3_calls=calls))
            return C.canonical(task)
    raise RuntimeError(f'F-DES 保护带重抽 {C.MAX_ATTEMPTS} 次仍无参考解（L3 调用 {calls}）')
