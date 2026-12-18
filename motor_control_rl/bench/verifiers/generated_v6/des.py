"""F-DES v6 单角度判分：§2 双点判定 + §3.2 边界估计裕量分 + §6 + §7。"""
import math

import numpy as np

from .common import guarded, simulate, finite_metric, margin_of

KAPPA = {'L1': 1.0, 'L2': 0.94, 'L3': 0.94, 'L1h': 0.94, 'L2h': 0.94}   # §3.2（第 5 版：L1h/L2h 与 L3 同一控制器限幅）
ENV_CODE = {'infra_failure': 'infra_failure', 'rejected_input': 'env_rejected_input', 'physical_failure': 'physical_failure'}


def boundary_estimate(series, duration_s, target_rpm, level):
    """§3.2：V̂ = √3/κ_L · mean(|v|) · max(1, |n*|/|n̄|)；失败返回 None。"""
    try:
        t = np.asarray(series['time_s'], dtype=float)
        vd = np.asarray(series['vd_v'], dtype=float)
        vq = np.asarray(series['vq_v'], dtype=float)
        n = np.asarray(series['speed_rpm'], dtype=float)
    except Exception:
        return None
    if t.ndim != 1 or len(t) == 0 or not (vd.shape == vq.shape == n.shape == t.shape):
        return None
    end = min(float(duration_s), float(t[-1]))
    start = max(round(end - min(0.1, end / 2), 12), float(t[0]))
    w = (t > start) & (t <= end)
    if not w.any():
        return None
    vw, qw, nw = vd[w], vq[w], n[w]
    if not (np.isfinite(vw).all() and np.isfinite(qw).all() and np.isfinite(nw).all()):
        return None
    vbar = float(np.mean(np.sqrt(vw ** 2 + qw ** 2)))
    nbar = float(np.mean(nw))
    if not (math.isfinite(vbar) and math.isfinite(nbar)) or nbar * target_rpm <= 0:
        return None
    vhat = math.sqrt(3) / KAPPA[level] * vbar * max(1.0, abs(target_rpm) / abs(nbar))
    if not math.isfinite(vhat) or vhat <= 0:     # V̂=0 时 V/V̂ 无定义（README 歧义 A9）
        return None
    return vhat


def _impl(task, sub, level, theta0, out, plant):
    p = task['public']
    V = float(sub['vdc_v']); delta = p['delta']; Vr = V * (1 - delta)
    reasons = out['failure_reasons']
    if Vr < 10:
        reasons.append('lower_voltage_below_10V')
        out.update(passed=False, margin=-1.0)
        return
    s = p['scenario']; target = s['target_speed_rpm']
    feas = p['feasibility']
    sse_lim = abs(target) * feas['steady_state_error_fraction']
    cur_lim = feas['peak_sampled_current_vector_a']
    submission = {'gains': p['controller_gains']}
    points = {}
    for label, volt in (('V', V), ('V_reduced', Vr)):       # 两次都执行并计费
        r = simulate(out, plant, {**s, 'vdc_v': volt}, submission, level, theta0, trace=(label == 'V'))
        info = dict(status=r['status'], feasible=False, evidence=False, missing=False, series=r.get('series'))
        if r['status'] == 'ok':
            e = finite_metric(r, 'steady_state_error_rpm'); c = finite_metric(r, 'peak_sampled_current_vector_a')
            if e is None or c is None:
                info['missing'] = True
            else:
                info['feasible'] = abs(e) <= sse_lim and c <= cur_lim
                info['evidence'] = not info['feasible']
        elif r['status'] == 'physical_failure':
            info['evidence'] = True
        points[label] = info
    hi, lo = points['V'], points['V_reduced']
    undefined = False
    # 失败原因（§6）
    for label, info in points.items():
        st = info['status']
        if st in ('infra_failure', 'rejected_input'):
            reasons.append(ENV_CODE[st] + '@' + label); undefined = True
        elif st == 'ok' and info['missing']:
            reasons.append('metric_missing@' + label); undefined = True
    if hi['status'] == 'physical_failure':
        reasons.append('physical_failure@V'); undefined = True
    if hi['status'] == 'ok' and not hi['missing'] and not hi['feasible']:
        reasons.append('high_point_infeasible')
    if lo['status'] == 'ok' and not lo['missing'] and lo['feasible']:
        reasons.append('low_point_feasible')
    out['passed'] = bool(hi['feasible'] and lo['evidence'])
    # 裕量分（§3.2）
    if undefined:
        out.update(margin=-1.0, u_min=None, binding=None)
        return
    vhat = boundary_estimate(hi['series'] or {}, s['duration_s'], target, level)
    if vhat is None:
        reasons.append('boundary_estimate_missing')
        if out['passed']:      # §3.2 A6：两点判定通过 → u=0、margin=0、binding=high、不输出 des_vhat
            out.update(margin=0.0, u_min=0.0, binding='high', des_vhat=None, des_sign_conflict=None)
        else:
            out.update(margin=-1.0, u_min=None, binding=None)
        return
    g = p['margin']['guard']['relative_voltage']
    u_hi = (V / vhat - 1) / g
    u_lo = (1 - Vr / vhat) / g
    u_raw, binding = (u_hi, 'high') if u_hi <= u_lo else (u_lo, 'low')
    if out['passed']:
        u = max(u_raw, 0.0); conflict = u_raw < 0
    else:
        u = min(u_raw, 0.0); conflict = u_raw > 0
    out.update(des_vhat=vhat, des_sign_conflict=bool(conflict), u_min=u, binding=binding,
               margin=margin_of(u, p['margin']['scale_c']), u_raw=u_raw)


def score(task, submission, level, theta0=0.0, *, plant=None):
    return guarded('F-DES', _impl, task, submission, level, theta0, plant)
