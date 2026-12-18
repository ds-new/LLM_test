"""F-EST v6：v5 物理分布与数据语义 + 连续裕量分。主判据对真值，与保真级和初始角无关：
不做 K 角度验收（0 次 L3），不做保护带（真值本身是裕量为 1 的可行解），不进参数偏移切片。"""
from dataclasses import asdict

import numpy as np
from pmsm_env.params import load_params

from . import common as C
from . import _guard
from .runtime import evaluate

FIELDS_BY_D = [['inertia_kgm2'], ['psi_f_wb', 'inertia_kgm2'], ['rs_ohm', 'lq_h', 'psi_f_wb', 'inertia_kgm2'],
               ['rs_ohm', 'lq_h', 'psi_f_wb', 'inertia_kgm2'], ['rs_ohm', 'lq_h', 'psi_f_wb', 'inertia_kgm2']]
TOL = [.025, .02, .10, .08, .06]
COLS = ['time_s', 'id_a', 'iq_a', 'vd_v', 'vq_v', 'speed_rpm']
PROMPT = ('由所给L3波形估计 parameters 指定的电机参数，仅提交 {"parameters":{全部待估字段:数值}}。表中电压是下一周期指令，'
          '不是同行电流对应的实际施加电压；不得直接当作瞬时功率。可用平均模型拟合但需考虑死区偏差。')


def generate(seed: int, difficulty: int, *, use_cache=True):
    d = difficulty
    ref = C.reference('F-EST', seed, d)
    if use_cache:
        hit = _guard.cached(ref)
        if hit is not None:
            return hit
    r = C.rng('F-EST', seed, d, 'public'); h = C.rng('F-EST', seed, d, 'hidden')
    fields = FIELDS_BY_D[d - 1]
    plant = {k: v * h.uniform(1.60, 1.80) if seed >= 3_000_000_000 else v * h.uniform(.65, 1.35) for k, v in C.NOMINAL.items() if k in fields}
    s = dict(vdc_v=400, target_speed_rpm=r.uniform(700, 1000), ramp_s=.12, load_torque_nm=r.uniform(3, 6), load_time_s=.16, duration_s=.24,
             iq_reference_limit_a=18, deadtime_s=1e-6, max_step_s=2e-6)
    excitation = {'id_reference_a': 4.0}
    res = evaluate(plant, s, excitation, 'L3', trace=True)
    if res['status'] != 'ok':
        raise RuntimeError(res['reason'])
    tr = res['series']
    ix = np.linspace(9, len(tr['time_s']) - 1, 36, dtype=int)
    data = [[round(float(tr[c][i]), 6) for c in COLS] for i in ix]
    bounds = {k: [C.NOMINAL[k] * .4, C.NOMINAL[k] * 2.4] for k in fields}
    p = C.base('F-EST', d)
    p.update(prompt=PROMPT, known={k: v for k, v in asdict(load_params()[0]).items() if k not in fields}, scenario=s, excitation=excitation,
             parameter_bounds=bounds, columns=COLS, data=data, relative_tolerance=TOL[d - 1],
             consistency={'channels': ['id_a', 'iq_a', 'speed_rpm'], 'scales': [20, 20, 1000], 'normalized_rmse_max': .08},
             margin=dict(formula='u=(tol−max_k|估计_k/真值_k−1|)/tol；M=tanh(u/scale_c)；非法输入 M=−1', scale_c=C.EST_SCALE_C),
             sample_semantics='每行time_s为周期终点t；id/iq/speed为t状态真值；vd/vq是本周期ISR新算的下一周期指令（采样角前推约定11.1），控制器内部有ADC量化；'
                              '非区间平均电压。时间s，电流A，电压V，转速rpm。36点为完整控制日志等距索引抽样，无插值。',
             success_criteria='每个待估参数相对真实值误差≤relative_tolerance；另报波形一致性NRMSE，不替代真值主判据。主判据与保真级、初始角无关。')
    hidden = dict(plant=plant, scoring={'kind': 'estimation_v6', 'fields': fields, 'relative_tolerance': TOL[d - 1], 'consistency': p['consistency']},
                  generation=dict(attempts=1, l3_calls=1),
                  physics_notes='数据由一次 L3（θ0=0，含1μs死区）生成；生成成功不证明可辨识。')
    task = C.pack(p, hidden, ref)
    if use_cache:
        _guard.store(ref, task, dict(family='F-EST', d=d, attempts=1, l3_calls=1, cpu_s=res['cpu_s']))
    return C.canonical(task)
