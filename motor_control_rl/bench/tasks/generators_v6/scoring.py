"""v6 出题人参考判分实现（供判卷人交叉核对；判卷人不得阅读本文件，只读 GENERATORS_V6.md）。

接口：
  score(task, submission, level, *, theta0=0.0, plant=None) -> 单角度结果（含 passed、margin、failure_reasons）
  robust_score(task, submission, k=None) -> K 角度稳健验收（L3）
  shift_score(task, submission, k=1, ratios=None) -> 参数偏移切片（L3，只评测）
不执行提交中的任何代码；提交只能是数值 JSON。
"""
import json
import math

import numpy as np

from . import common as C
from . import runtime as R

FAMILY_SUB = {'F-TUN': 'gains', 'F-DES': None, 'F-EST': 'parameters'}


class Rejected(ValueError):
    pass


# ---------------- 输入解析（规格 §2） ----------------
def _finite(v):
    """精确 int/float（拒绝 bool、numpy 标量等子类以外的类型），有限，且 int 可无溢出转为 float（规格 §1.2.4，A14）。"""
    if type(v) not in (int, float):
        return False
    try:
        return math.isfinite(float(v))
    except OverflowError:
        return False


def parse(value, public):
    family = public['family']

    def pairs(items):
        obj = {}
        for k, v in items:
            if k in obj:
                raise Rejected('JSON 重复键: ' + k)
            obj[k] = v
        return obj

    def bad_constant(v):
        raise Rejected('JSON 非有限常量: ' + v)

    if isinstance(value, (bytes, bytearray)):          # M1：只收 str 或 dict
        raise Rejected('提交必须是 str（JSON 文本）或 dict；bytes/bytearray 一律拒绝')
    if type(value) is str:
        try:
            value = json.loads(value, object_pairs_hook=pairs, parse_constant=bad_constant)
        except Rejected:
            raise
        except Exception as exc:
            raise Rejected('JSON 解析失败: ' + type(exc).__name__)
    if type(value) is not dict:
        raise Rejected('提交必须是 JSON 对象')
    if family == 'F-DES':
        if set(value) != {'vdc_v'}:
            raise Rejected('F-DES 只允许键 vdc_v')
        values, bounds = value, public['submission_bounds']
    else:
        key = FAMILY_SUB[family]
        if set(value) != {key} or type(value[key]) is not dict or not value[key]:
            raise Rejected(f'{family} 只允许非空对象键 {key}')
        values = value[key]
        bounds = public['gain_bounds'] if family == 'F-TUN' else public['parameter_bounds']
        if family == 'F-EST' and set(values) != set(bounds):
            raise Rejected('待估字段必须与 parameter_bounds 完全相等')
    for k, v in values.items():
        if type(k) is not str or k not in bounds:
            raise Rejected('未知字段: ' + str(k))
        if not _finite(v):
            raise Rejected('叶值必须为有限数字（拒绝 bool、字符串、null、数组）: ' + k)
        lo, hi = bounds[k]
        if not lo <= v <= hi:
            raise Rejected('超出 public 闭区间: ' + k)
    return value


# ---------------- 裕量 ----------------
def squash(u, c):
    """M = tanh(u / c)；u 为最紧一项的归一化裕量，c 为该族 public.margin.scale_c。"""
    return math.tanh(u / c)


def _metric_u(result, name, threshold, guard, absolute=False):
    v = (result.get('metrics') or {}).get(name)
    if result.get('status') != 'ok' or not _finite(v):
        return None, None
    x = abs(v) if absolute else v
    return x, (threshold - x) / guard


def _new(level, theta0):
    return dict(passed=False, margin=-1.0, u_min=None, binding=None, checks=[], failure_reasons=[], level=level,
                theta0_rad=theta0, l3_calls=0, consistency_l3_calls=0, cpu_s=0.0, evaluations=[], status='ok')


def _run(out, plant, scenario, submission, level, theta0, trace=False, counter='l3_calls'):
    try:
        r = R.evaluate(plant, scenario, submission, level, theta0=theta0, trace=trace)
    except Exception as exc:  # 适配层异常：基础设施失败，不计 L3（规格 §7，A10）
        r = dict(status='infra_failure', reason=f'{type(exc).__name__}: {exc}', metrics=None, cpu_s=0.0, l3_call=False)
    out['evaluations'].append({k: r.get(k) for k in ('status', 'reason', 'cpu_s', 'wall_s', 'compiled', 'cache_hit', 'l3_call', 'theta0_rad')})
    out[counter] = out.get(counter, 0) + int(r.get('l3_call') is True)
    out['cpu_s'] += r.get('cpu_s') or 0.0
    return r


def _status_reason(status):
    return {'physical_failure': 'physical_failure', 'infra_failure': 'infra_failure',
            'rejected_input': 'env_rejected_input'}.get(status, status)


# ---------------- F-TUN ----------------
TUN_METRICS = ('overshoot_percent', 'settling_time_s', 'steady_state_error_rpm',
               'peak_sampled_current_vector_a', 'voltage_saturation_fraction')


def tun_thresholds(public, scenario):
    L = public['limits']
    return {'overshoot_percent': L['overshoot_percent'], 'settling_time_s': L['settling_time_s'],
            'steady_state_error_rpm': abs(scenario['target_speed_rpm']) * L['steady_state_error_fraction'],
            'peak_sampled_current_vector_a': L['peak_sampled_current_vector_a'],
            'voltage_saturation_fraction': L['voltage_saturation_fraction']}


def check_graded(g):
    """V28：public.margin.graded 必须是 JSON 列表（Python list），元素为 F-TUN 指标名字符串、非空、无重复。返回集合；不合法抛 TaskCorrupt。
    判分不读 tuning_mode（graded 与 limits 已完整描述计分口径）。"""
    if type(g) is not list or not g or any(type(x) is not str for x in g) or len(set(g)) != len(g) or not set(g) <= set(TUN_METRICS):
        raise TaskCorrupt('margin.graded 必须是 F-TUN 指标名的非空、无重复 JSON 列表')
    return set(g)


def _tun(task, sub, level, theta0, plant, out):
    """所有工况都仿真（规格 §2）；失败原因列出全部（A19/总控：缺指标时其余阈值失败照列）。
    V14：status=ok 且 settling_time_s 为 null（末尾不在 1% 带内）→ 实测按上界 = 该工况 duration_s 计，原因 settling_not_reached。"""
    p = task['public']; guard = p['margin']['guard']
    graded = check_graded(p.get('margin', {}).get('graded'))   # 第 4 版 V18（V28：仿真前校验，不合法 = 任务损坏、0 次 L3）
    gains = {**p['default_gains'], **sub['gains']}
    us = []; hard = False; ok_all = True
    for i, scenario in enumerate(task['hidden']['scenarios']):
        r = _run(out, plant, scenario, {'gains': gains}, level, theta0)
        if r['status'] != 'ok':
            out['failure_reasons'].append(_status_reason(r['status']))
            out['checks'].append(dict(name=f'{i}/status', measured=r['status'], passed=False))
            hard = True; ok_all = False
            continue
        thr = tun_thresholds(p, scenario)
        for name in TUN_METRICS:
            x, u = _metric_u(r, name, thr[name], guard[name], absolute=(name == 'steady_state_error_rpm'))
            if u is None and name == 'settling_time_s' and (r.get('metrics') or {}).get(name) is None:
                x = float(scenario['duration_s']); u = (thr[name] - x) / guard[name]
                out['checks'].append(dict(name=f'{i}/{name}', measured=x, threshold=thr[name], u=u, passed=False,
                                          detail='settling_not_reached：按上界 duration_s 计'))
                out['failure_reasons'].append('settling_not_reached'); ok_all = False
                us.append((u, name)); continue          # u<0，无论是否 graded 都计入
            ok = u is not None and u >= 0
            out['checks'].append(dict(name=f'{i}/{name}', measured=x, threshold=thr[name], u=u, passed=ok))
            if u is None:
                out['failure_reasons'].append('metric_missing:' + name); hard = True; ok_all = False
                continue
            if not ok:
                out['failure_reasons'].append('threshold:' + name); ok_all = False
            if name in graded or u < 0:
                us.append((u, name))
    if hard:
        return False, None, None
    umin = min(u for u, _ in us)
    binding = next(n for u, n in us if u == umin)      # 并列：按工况顺序、再按 §3.1 表顺序取第一个（A13）
    return ok_all, umin, binding


# ---------------- F-DES ----------------
KAPPA = {'L1': 1.0, 'L2': 0.94, 'L3': 0.94, 'L1h': 0.94, 'L2h': 0.94}   # 电压指令限幅系数（L1 avg_sqrt3；L2/L3 及阶梯 v2 的 L1h/L2h 为 0.94）


def des_boundary_estimate(r, level, target_rpm, duration_s):
    """由高点一次仿真估计该级别、该角度下的边界电压 V̂（规格 §F-DES 裕量）：
    V̂ = √3/κ_L × mean_{t∈(T−0.1,T]} sqrt(vd²+vq²) × max(1, |n*|/|n̄|)，n̄ 为同窗口平均转速。"""
    s = r.get('series') or {}
    t = np.asarray(s.get('time_s', []), float)
    if t.size < 2:
        return None
    end = min(duration_s, float(t[-1])); start = max(round(end - min(.1, end / 2), 12), float(t[0]))
    w = (t > start) & (t <= end)
    v = np.hypot(np.asarray(s['vd_v'], float)[w], np.asarray(s['vq_v'], float)[w])
    n = float(np.mean(np.asarray(s['speed_rpm'], float)[w]))
    if not w.any() or not np.all(np.isfinite(v)) or not math.isfinite(n) or n * target_rpm <= 0:
        return None
    return math.sqrt(3) / KAPPA[level] * float(np.mean(v)) * max(1.0, abs(target_rpm) / abs(n))


def _des(task, sub, level, theta0, plant, out):
    p = task['public']; delta = p['delta']; gv = p['margin']['guard']['relative_voltage']
    thr = {'steady_state_error_rpm': abs(p['scenario']['target_speed_rpm']) * p['feasibility']['steady_state_error_fraction'],
           'peak_sampled_current_vector_a': p['feasibility']['peak_sampled_current_vector_a']}
    V = sub['vdc_v']; low = V * (1 - delta)
    if low < 10:
        out['failure_reasons'].append('lower_voltage_below_10V')
        out['checks'].append(dict(name='lower_voltage_v', measured=low, threshold=10, passed=False))
        return False, None, None
    hard = []; feas = [None, None]; vhat = None
    for j, (label, volt) in enumerate((('V', V), ('V_reduced', low))):
        r = _run(out, plant, {**p['scenario'], 'vdc_v': volt}, {'gains': p['controller_gains']}, level, theta0, trace=(j == 0))
        st = r['status']
        if st == 'ok':
            m = r.get('metrics') or {}
            vals = {}
            for name in thr:
                v = m.get(name)
                vals[name] = abs(v) if (_finite(v) and name == 'steady_state_error_rpm') else v if _finite(v) else None
                out['checks'].append(dict(name=f'{label}/{name}', measured=vals[name], threshold=thr[name]))
            if any(v is None for v in vals.values()):
                hard.append('metric_missing@' + label); continue
            feas[j] = all(vals[k] <= thr[k] for k in thr)
            if j == 0:
                vhat = des_boundary_estimate(r, level, p['scenario']['target_speed_rpm'], p['scenario']['duration_s'])
        elif st == 'physical_failure' and j == 1:
            feas[j] = False                                   # 低点物理失效 = 不可行证据，不记代码（A3）
        else:
            hard.append(_status_reason(st) + '@' + label)
    # 判定类代码只在该点 status=ok 且指标齐全时记（A4）；硬失败代码每点各记一条
    if feas[0] is False:
        out['failure_reasons'].append('high_point_infeasible')
    if feas[1] is True:
        out['failure_reasons'].append('low_point_feasible')
    out['failure_reasons'].extend(hard)
    if hard:
        return False, None, None
    passed = bool(feas[0]) and feas[1] is False
    out['checks'].append(dict(name='boundary', measured=feas, threshold=[True, False], passed=passed))
    if vhat is None or not vhat > 0:                           # A9：V̂ ≤ 0 同样视为估计失败
        out['failure_reasons'].append('boundary_estimate_missing')
        if passed:                                             # A6：通过时 u=0（margin 0），判定不变
            out['des_sign_conflict'] = None       # B3：没有边界估计 → null
            return True, 0.0, 'high'
        return False, None, None
    u_hi = (V / vhat - 1) / gv; u_lo = (1 - low / vhat) / gv
    u = min(u_hi, u_lo)
    out['checks'].append(dict(name='boundary_estimate_v', measured=vhat, u_hi=u_hi, u_lo=u_lo))
    out['des_vhat'] = vhat
    out['des_sign_conflict'] = (u >= 0) != passed
    u = max(u, 0.0) if passed else min(u, 0.0)
    return passed, u, 'high' if u_hi <= u_lo else 'low'


# ---------------- F-EST ----------------
def _est(task, sub, level, theta0, plant, out, consistency):
    p = task['public']; truth = task['hidden']['plant']; tol = p['relative_tolerance']
    errs = {}
    for k in p['parameter_bounds']:                 # 按 public.parameter_bounds 的键顺序（A13）
        v = sub['parameters'][k]
        e = abs(v / truth[k] - 1)
        errs[k] = e
        ok = e <= tol
        out['checks'].append(dict(name=k + '/relative_error', measured=e, threshold=tol, passed=ok))
        if not ok:
            out['failure_reasons'].append('tolerance:' + k)
    emax = max(errs.values()); k_worst = next(k for k, e in errs.items() if e == emax)
    u = (tol - errs[k_worst]) / tol      # 单位 = 容差；u≤1
    out['consistency'] = None
    if consistency:
        out['consistency'] = _consistency(task, sub, level, out)
    return all(e <= tol for e in errs.values()), u, k_worst


def _consistency(task, sub, level, out):
    p = task['public']
    r = _run(out, {**p['known'], **sub['parameters']}, p['scenario'], p['excitation'], level, 0.0, trace=True,
             counter='consistency_l3_calls')   # A17：不计入 l3_calls
    try:
        if r['status'] != 'ok':
            raise ValueError(r['status'])
        s = r['series']; t = np.asarray(s['time_s'], float); data = np.asarray(p['data'], float)
        times = data[:, p['columns'].index('time_s')]
        if times.min() < t[0] or times.max() > t[-1]:
            raise ValueError('时间覆盖不足')
        res = [(np.interp(times, t, np.asarray(s[c], float)) - data[:, p['columns'].index(c)]) / sc
               for c, sc in zip(p['consistency']['channels'], p['consistency']['scales'])]
        n = float(np.sqrt(np.mean(np.square(res))))
        return dict(nrmse=n, passed=bool(math.isfinite(n) and n <= p['consistency']['normalized_rmse_max']))
    except Exception as exc:
        return dict(nrmse=None, passed=False, detail=str(exc))


# ---------------- 入口 ----------------
class TaskCorrupt(ValueError):
    pass


def _check_public(task):
    """题面完整性（规格 §8.7）：hidden.public_sha256 必须存在且等于 SHA256(dumps(public))。不符 → 任务损坏（infra_failure）。"""
    d = task['hidden'].get('public_sha256')
    if not isinstance(d, str) or d != C.public_digest(task['public']):
        raise TaskCorrupt('public_sha256 缺失或与题面不符')

def score(task, submission, level, *, theta0=0.0, plant=None, consistency=False):
    out = _new(level, theta0)
    try:
        if level not in C.LEVELS:
            raise Rejected('level 只允许 ' + '/'.join(C.LEVELS))
        if type(theta0) not in (int, float) or not math.isfinite(theta0):
            raise Rejected('θ0 必须是有限实数（拒绝 bool）')
        if level not in C.THETA0_LEVELS and theta0 != 0.0:
            raise Rejected('θ0 只适用于 L3（L1/L2/L1h/L2h 只接受 0，V49）')
        p = task['public']
        if p.get('version') != C.VERSION:
            raise Rejected('任务版本不是 ' + C.VERSION)
        if p.get('family') not in ('F-TUN', 'F-DES', 'F-EST'):
            raise Rejected('未知任务族')
        sub = parse(submission, p)
        _check_public(task)
        pl = task['hidden']['plant'] if plant is None else plant
        fam = p['family']
        if fam == 'F-TUN':
            passed, u, binding = _tun(task, sub, level, theta0, pl, out)
        elif fam == 'F-DES':
            passed, u, binding = _des(task, sub, level, theta0, pl, out)
        else:
            passed, u, binding = _est(task, sub, level, theta0, pl, out, consistency)
        out['passed'] = bool(passed)
        out['u_min'] = None if u is None else (u if math.isfinite(u) else 1e9)
        out['binding'] = binding
        out['margin'] = -1.0 if u is None else squash(min(u, 1e9), p['margin']['scale_c'])
        if u is not None and u > 0 and not out['passed'] or u is not None and u < 0 and out['passed']:
            raise AssertionError('裕量符号与判定不一致')
        sts = [e['status'] for e in out['evaluations']]
        out['status'] = next((s for s in ('infra_failure', 'rejected_input', 'physical_failure') if s in sts), 'ok')
    except Rejected as exc:
        out.update(status='rejected_input', passed=False, margin=-1.0, u_min=None, binding=None,
                   failure_reasons=['rejected_input'], reject_reason=str(exc))
    except Exception as exc:   # A15：任务对象损坏等可信端错误 → infra_failure（不是提交的错）
        out.update(status='infra_failure', passed=False, margin=-1.0, u_min=None, binding=None,
                   failure_reasons=['infra_failure'], reject_reason=f'{type(exc).__name__}: {exc}')
    if not out['passed'] and not out['failure_reasons']:
        out['failure_reasons'].append('unspecified')
    out['failure_reasons'] = sorted(set(out['failure_reasons']))   # 规格 §6：去重、按码位排序
    try:
        if task['public']['family'] == 'F-DES':                     # B3：F-DES 恒输出这两个键，无估计时为 null
            out.setdefault('des_vhat', None); out.setdefault('des_sign_conflict', None)
    except Exception:
        pass
    return out


def robust_score(task, submission, k=None, *, plant=None):
    """稳健验收（L3，规格 §4）。角度集合默认取 public.robust_acceptance.initial_mechanical_angles_rad，k 可覆盖（只用于实验）。

    输出（三个口径同时给出）：
      robust_passed / robust_margin / u_mean   主口径（平均裕量）：K 个角的 u_j（单角度 u_min）的算术平均 ū ≥ 0；
                                               M = tanh(ū/scale_c)。任一角无 u（物理失效/基础设施/缺指标/环境拒绝）→ 不通过，M=−1。
      allpass_passed / allpass_margin          次要口径：K 个角全部 passed；M = K 个单角度 margin 的最小值。
      single                                   θ0=0 的单角度结果（= v5 口径）。
    F-EST：与角度无关，0 次 L3，三个口径都等于主判据。
    """
    try:
        p = task['public']
        fam = p['family']
        if fam != 'F-EST':
            angles = C.angle_set(k) if k is not None else list(p['robust_acceptance']['initial_mechanical_angles_rad'])
            if not angles or any(type(a) not in (int, float) or not math.isfinite(a) for a in angles):
                raise ValueError('robust_acceptance.initial_mechanical_angles_rad 必须是非空有限数列表')
    except Exception as exc:     # 规格 §1.2.7：任务对象损坏 → infra_failure（不仿真）
        r = _new('L3', 0.0)
        r.update(status='infra_failure', failure_reasons=['infra_failure'], reject_reason=f'{type(exc).__name__}: {exc}')
        try:
            if task['public']['family'] == 'F-DES':      # §4.2：F-DES 的 single 恒带两个 null 键
                r['des_vhat'] = None; r['des_sign_conflict'] = None
        except Exception:
            pass
        return dict(robust_passed=False, robust_margin=-1.0, u_mean=None, allpass_passed=False, allpass_margin=-1.0,
                    single=r, per_angle=[], angles=[], l3_calls=0, failure_reasons=['infra_failure'])
    if fam == 'F-EST':          # B2：F-EST 没有 L3 角度，per_angle 为空
        r = score(task, submission, 'L3')
        return dict(robust_passed=r['passed'], robust_margin=r['margin'], u_mean=r['u_min'], allpass_passed=r['passed'],
                    allpass_margin=r['margin'], single=r, per_angle=[], angles=[], l3_calls=r['l3_calls'],
                    failure_reasons=r['failure_reasons'])
    per = []
    for th in angles:
        r = score(task, submission, 'L3', theta0=th, plant=plant)
        per.append(r)
        if 'rejected_input' in r['failure_reasons']:
            break   # 非法输入：不再仿真
    complete = len(per) == len(angles)   # per_angle 可能短于 angles（第一个角即非法输入，A8）
    us = [r['u_min'] for r in per]
    hard = (not complete) or any(u is None for u in us)
    u_mean = None if hard else sum(us) / len(us)
    # 平局规则：u_mean 恰为 0 时只有各角都 passed 才算通过（F-DES 判定失败而 u 被截到 0 的情形；规格 §4.1）。
    passed = (u_mean is not None) and (u_mean > 0 or (u_mean == 0 and all(r['passed'] for r in per)))
    margin = -1.0 if u_mean is None else squash(u_mean, p['margin']['scale_c'])
    allpass = complete and all(r['passed'] for r in per)
    reasons = sorted({x for r in per for x in r['failure_reasons']})
    if len({r['passed'] for r in per}) > 1:
        reasons.append('angle_inconsistent')
    if len(angles) >= 2 and u_mean is not None and u_mean < 0:   # A5：只在 K≥2 且平均 < 0 时
        reasons.append('mean_margin_negative')
    if passed:   # B1：通过时只保留信息类代码
        reasons = [x for x in reasons if x in ('angle_inconsistent', 'boundary_estimate_missing')]
    reasons = sorted(set(reasons))
    return dict(robust_passed=passed, robust_margin=margin, u_mean=u_mean,
                allpass_passed=allpass, allpass_margin=min(r['margin'] for r in per),
                single=per[0], per_angle=per, angles=list(angles),
                l3_calls=sum(r['l3_calls'] for r in per), failure_reasons=reasons)


def shift_score(task, submission, k=None, ratios=None):
    """参数偏移切片（V4/V13）：plant 按比例偏移，与主评测同一稳健口径（角度集合同 public）；F-EST 不适用。"""
    if task['public']['family'] == 'F-EST':
        raise ValueError('F-EST 不适用参数偏移切片')
    plant = R.shifted_plant(task['hidden']['plant'], C.shift_ratios() if ratios is None else ratios)
    return robust_score(task, submission, k, plant=plant)
