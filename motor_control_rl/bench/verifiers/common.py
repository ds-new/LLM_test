"""独立判分：仅任务契约、隐藏真值及本次可信物理计算。"""
import json
import math
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'env'))
from pmsm_env.params import load_params
from pmsm_env.schema import validate, SOURCE_SCHEMA
from pmsm_env.dq_model import simulate_dq
from pmsm_env.switching import simulate_switching, INCLUDE


def assets(task_id):
    return (json.loads((ROOT/'tasks'/f'{task_id}.json').read_text()),
            json.loads((ROOT/'tasks/hidden'/task_id/'grading.json').read_text()))


def clean_source():
    return {n: (INCLUDE/n).read_text() for n in SOURCE_SCHEMA['required']}


def switching(arguments, source=None, trust_mode='trusted'):
    if trust_mode != 'trusted':
        raise ValueError('仅支持已授权可信代码')
    # 始终传快照头，避免默认构建写入 vendor；不复用候选状态或缓存。
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix='.simulation-') as tmp:
        base = Path(tmp)
        headers = base/'headers'
        headers.mkdir()
        for name, text in (source if source is not None else clean_source()).items():
            (headers/name).write_text(text)
        return simulate_switching(base/'result', headers=headers, **arguments)


def mean(result, key):
    s = result['series']; t = s['time_s']
    return float(np.mean(s[key][(t > 1.1) & (t <= 1.2)]))


def first_reach(limit):
    r = simulate_dq(voltage_limit_mode='switching_0p94', vdc_v=400,
                    duration_s=.2, iq_reference_limit_a=limit,
                    speed_reference={'kind':'step','final':800,'start_s':0},
                    load_torque={'kind':'step','final':5,'start_s':0})
    s = r['series']; indices = np.flatnonzero(s['speed_rpm'] >= 792)
    return float(s['time_s'][indices[0]]) if len(indices) else math.inf


def design_value(task_id):
    m, _ = load_params()
    def operating(rpm):
        w = rpm*2*math.pi/60
        iq = (28 + m.friction_nm_per_rad_s*w)/(1.5*m.pole_pairs*m.psi_f_wb)
        return iq, math.hypot(-m.pole_pairs*w*m.lq_h*iq,
                             m.rs_ohm*iq + m.pole_pairs*w*m.psi_f_wb)
    if task_id.endswith('01'):
        return operating(1200)[1]*math.sqrt(3)/.94
    if task_id.endswith('02'):
        return 1.5*m.pole_pairs*m.psi_f_wb*12
    if task_id.endswith('03'):
        lo, hi = 0., 10000.
        for _ in range(60):
            mid = (lo+hi)/2; iq, voltage = operating(mid)
            if iq <= 20 and voltage <= 300*.94/math.sqrt(3): lo = mid
            else: hi = mid
        return lo
    if task_id.endswith('04'):
        return mean(switching({'deadtime_s':0}), 'speed_rpm')-mean(switching({'deadtime_s':1e-6}), 'speed_rpm')
    lo, hi = .1, 20.
    for _ in range(19):
        mid = (lo+hi)/2
        if first_reach(mid) <= .1501+1e-12: hi = mid
        else: lo = mid
    return hi


def verify_task(task_id, submission):
    checks = []; start = time.monotonic()
    def check(name, passed, detail):
        checks.append({'name':name, 'passed':bool(passed), 'detail':str(detail)})
    def upper(name, value, limit):
        check(name, math.isfinite(value) and value <= limit+1e-12,
              f'本次重算 {value:.12g}；上限 {limit:.12g}')
    def relative(name, value, expected, tolerance):
        error = abs(value-expected)/abs(expected)
        check(name, error <= tolerance+1e-12,
              f'提交 {value:.12g}；独立值 {expected:.12g}；相对误差 {error:.8g}；容差 {tolerance}')
    try:
        task, hidden = assets(task_id)
        validate(submission, task['submission_format'])
        def bounds(v):
            if isinstance(v, dict):
                for x in v.values(): bounds(x)
            elif isinstance(v, (int,float)) and not isinstance(v,bool):
                if abs(v)>1e8: raise ValueError('数值超过保护范围1e8（假设）')
        bounds(submission)
        if 'controller_source' in submission: validate(submission['controller_source'], SOURCE_SCHEMA)
        check('structure', True, '完整字段、类型、有限值、范围及字段名单位通过；拒绝额外字段')
        limits = {c['metric']:c['threshold'] for c in task['success_criteria']}
        if 'EST' in task_id:
            for k, value in hidden['machine_variant'].items():
                relative(k, submission[k], value, limits['parameter_relative_error'])
            if task_id.endswith('05'):
                check('identifiable', submission['single_equation_identifiable'] is False, '一个q轴方程不能唯一识别两个参数')
                check('rank', submission['single_equation_rank']==1, '非零iq、非零电角速度构成非零1×2行，秩为1')
        elif 'DES' in task_id:
            key = next(iter(task['submission_format']['properties']))
            relative(key, submission[key], design_value(task_id), limits['relative_answer_error'])
            if task_id.endswith('05'):
                upper('first_reach_time', first_reach(submission[key]), limits['first_reach_time'])
                lower = submission['iq_infeasible_lower_a']
                check('current_bracket_width', 0 < submission[key]-lower <= limits['current_bracket_width']+1e-12, f'上下界差 {submission[key]-lower:.12g} A，须(0,0.01]')
                reach = first_reach(lower)
                check('lower_bound_infeasible', reach > .1501+1e-12, f'下界首次到达 {reach} s，必须晚于0.1501 s或未达到')
        elif task_id == 'T-TUN-01':
            m,_ = load_params(); ki = submission['ki_current_v_per_a_s']
            for axis, inductance in [('d',m.ld_h),('q',m.lq_h)]:
                kp = submission[f'kp_{axis}_v_per_a']
                relative(axis+'_pole', ki/kp, m.rs_ohm/inductance, limits['pole_cancellation_relative_error'])
                # |(Kp*jw+Ki)/(L*(jw)^2+(R+Kp)*jw+Ki)|²=1/2
                b = (m.rs_ohm+kp)**2-2*inductance*ki-2*kp*kp
                w2 = (-b+math.sqrt(b*b+4*inductance**2*ki**2))/(2*inductance**2)
                upper(axis+'_bandwidth_error_hz', abs(math.sqrt(w2)/(2*math.pi)-300), limits['bandwidth_error_hz'])
        elif 'TUN' in task_id:
            m,_ = load_params()
            variants = hidden.get('variants', [{'rs_scale':1,'inertia_scale':1}])
            for ci, case in enumerate(hidden['cases']):
                for vi, variant in enumerate(variants):
                    if task_id in ('T-TUN-02','T-TUN-04'):
                        plant = replace(m, rs_ohm=m.rs_ohm*variant['rs_scale'], inertia_kgm2=m.inertia_kgm2*variant['inertia_scale'])
                        r = simulate_dq(**case, gains=submission['gains'], _plant=plant)
                        target = case['speed_reference']['final']
                    else:
                        r = switching({**case,'gains':submission['gains']}); target = case['target_speed_rpm']
                    s=r['series']; t=s['time_s']; y=s['speed_rpm']
                    if any(not np.isfinite(v).all() for v in s.values()): raise ValueError('非有限轨迹')
                    mask=t>=.6-1e-12; times=t[mask]; outside=np.flatnonzero(abs(y[mask]-target)>abs(target)*.01)
                    recovery = (math.inf if outside[-1]==len(times)-1 else float(times[outside[-1]+1]-.6)) if len(outside) else 0.
                    values = {'steady_speed_error':abs(mean(r,'speed_rpm')-target), 'recovery_time':recovery,
                              'directional_overshoot':max(0.,float(np.max(np.sign(target)*y))-abs(target))/abs(target)*100,
                              'sampled_current_peak':float(np.max(np.hypot(s['id_a'],s['iq_a'])))}
                    for k,v in values.items(): upper(f'case{ci}/variant{vi}/{k}',v,limits[k])
        else:
            from verifiers.interface_checks import interface_checks
            checks.extend(interface_checks(submission['controller_source']))
            for i, case in enumerate(hidden['cases']):
                baseline = switching(case)
                candidate = switching(case, submission['controller_source'], trust_mode='trusted')
                s = candidate['series']
                check(f'case{i}/finite_state', all(np.isfinite(v).all() for v in s.values()), '本次编译成功；固定ABI驱动全部记录有限')
                count = candidate['metadata']['energy']['shoot_through_count']
                check(f'case{i}/shoot_through_count', count == 0, f'可信桥臂积分检测直通次数 {count}')
                upper(f'case{i}/speed_delta', abs(mean(candidate,'speed_rpm')-mean(baseline,'speed_rpm')), limits['mean_speed_reference_delta'])
                upper(f'case{i}/torque_delta', abs(mean(candidate,'torque_cycle_mean_nm')-mean(baseline,'torque_cycle_mean_nm')),limits['mean_torque_reference_delta'])
                upper(f'case{i}/sampled_current_peak',float(np.max(np.hypot(s['id_a'],s['iq_a']))),limits['sampled_current_peak'])
    except Exception as exc:
        check('validation_or_execution', False, f'拒绝：{type(exc).__name__}: {str(exc)[:800]}')
    return {'task_id':task_id,'score':sum(c['passed'] for c in checks)/len(checks),
            'passed':all(c['passed'] for c in checks),'checks':checks,'elapsed_s':time.monotonic()-start}
