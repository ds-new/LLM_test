"""§4 稳健验收与 §5 参数偏移切片。"""
import math

from . import tun, des, est
from .common import finite_number, margin_of

SINGLE = {'F-TUN': tun.score, 'F-DES': des.score}


def _angles(public):
    a = public['robust_acceptance']['initial_mechanical_angles_rad']
    if type(a) is not list or not a or not all(finite_number(x) for x in a):
        raise ValueError('robust_acceptance.initial_mechanical_angles_rad 非法（须为非空有限数列表）')
    return [float(x) for x in a]


def _finish(out):
    out['failure_reasons'] = sorted(set(out['failure_reasons']))
    return out


def aggregate(family, scale_c, angles, per_angle):
    """§4.1：由 K 个单角度结果聚合三个口径与失败原因（纯函数，便于用算例自测）。"""
    us = [r['u_min'] for r in per_angle]
    passes = [bool(r['passed']) for r in per_angle]
    margins = [r['margin'] for r in per_angle]
    if any(u is None for u in us):
        u_mean = None; robust_passed = False; robust_margin = -1.0
    else:
        u_mean = sum(us) / len(us)
        robust_passed = u_mean > 0 or (u_mean == 0 and all(passes))
        robust_margin = margin_of(u_mean, scale_c)
    reasons = set()
    for r in per_angle:
        reasons.update(r['failure_reasons'])
    inconsistent = len(set(passes)) > 1
    if robust_passed:      # §4.1 B1：只保留信息类代码
        reasons = (reasons & {'boundary_estimate_missing'}) | ({'angle_inconsistent'} if inconsistent else set())
    else:
        if len(per_angle) >= 2 and u_mean is not None and u_mean < 0:     # §4.1 A5
            reasons.add('mean_margin_negative')
        if inconsistent:
            reasons.add('angle_inconsistent')
    return dict(family=family, level='L3', angles=list(angles),
                robust_passed=robust_passed, robust_margin=robust_margin, u_mean=u_mean,
                allpass_passed=all(passes), allpass_margin=min(margins),
                single=per_angle[0], per_angle=per_angle, l3_calls=sum(r['l3_calls'] for r in per_angle),
                failure_reasons=sorted(reasons))


def _bad(family, code, msg, per_angle=True):
    """不仿真的整体失败（未知族 → rejected_input；题面角度无法确定 → infra_failure，§4.2：per_angle=[]、angles=[]）。"""
    one = dict(family=family, passed=False, margin=-1.0, u_min=None, binding=None, failure_reasons=[code], status=code,
               level='L3', theta0_rad=0.0, l3_calls=0, consistency_l3_calls=0, evaluations=[], reject_reason=msg)
    if family == 'F-DES':
        one.update(des_vhat=None, des_sign_conflict=None)
    return dict(family=family, level='L3', angles=[], robust_passed=False, robust_margin=-1.0, u_mean=None,
                allpass_passed=False, allpass_margin=-1.0, single=one, per_angle=[one] if per_angle else [], l3_calls=0,
                failure_reasons=[code])


def robust_score(task, submission, *, plant=None, consistency=False):
    """稳健验收（L3）。plant 仅供 §5 偏移切片传入偏移后的被控对象。"""
    try:
        public = task['public']; family = public.get('family')
    except Exception as exc:
        return _bad(None, 'infra_failure', f'任务对象损坏: {type(exc).__name__}', per_angle=False)
    if family == 'F-EST':
        r = est.score(task, submission, 'L3', 0.0, consistency=consistency)
        return _finish(dict(family=family, level='L3', angles=[], robust_passed=r['passed'], robust_margin=r['margin'],
                            u_mean=r['u_min'], allpass_passed=r['passed'], allpass_margin=r['margin'],
                            single=r, per_angle=[], l3_calls=r['l3_calls'], failure_reasons=list(r['failure_reasons'])))
    if family not in SINGLE:
        return _bad(family, 'rejected_input', '未知任务族')
    scorer = SINGLE[family]
    try:
        angles = _angles(public)
        scale_c = public['margin']['scale_c']
    except Exception as exc:
        return _bad(family, 'infra_failure', f'{type(exc).__name__}: {exc}', per_angle=False)
    per_angle = []
    for j, theta in enumerate(angles):          # 按 A 的顺序逐个判分
        r = scorer(task, submission, 'L3', theta, plant=plant)
        per_angle.append(r)
        if j == 0 and r['status'] == 'rejected_input' and 'rejected_input' in r['failure_reasons']:
            # §4.2：第一个角度即 §1.2 rejected_input → 不再仿真，三个口径都不通过
            return dict(family=family, level='L3', angles=angles, robust_passed=False, robust_margin=-1.0, u_mean=None,
                        allpass_passed=False, allpass_margin=-1.0, single=r, per_angle=per_angle, l3_calls=0,
                        failure_reasons=['rejected_input'])
    return aggregate(family, scale_c, angles, per_angle)


def shift_score(task, submission, ratios=None, *, absolute=None):
    """§5 参数偏移切片：plant'[f] = plant[f]·S_f/N_f（缺省键先取 bench 标称），同一稳健口径。F-EST 不适用。"""
    from tasks.generators_v6 import common as G, runtime
    family = task['public'].get('family')
    if family == 'F-EST':
        raise ValueError('F-EST 不进参数偏移切片（§5）')
    if ratios is None:
        ratios = G.shift_ratios(absolute)
    plant = runtime.shifted_plant(task['hidden']['plant'], ratios)     # §11.3：缺键先取 bench 标称（A16）
    out = robust_score(task, submission, plant=plant)
    out['shift_ratios'] = dict(ratios)
    return out
