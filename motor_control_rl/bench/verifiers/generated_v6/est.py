"""F-EST v6 判分：§2 真值容差 + §3.3 裕量分；不仿真（l3_calls=0）。
波形一致性（v5 辅助判据）只在 consistency=True 时计算并单列（`consistency` 字段，其仿真次数记在
`consistency_l3_calls`，不并入 l3_calls），从不影响 passed/margin。"""
import math

import numpy as np

from .common import guarded, simulate, margin_of


def _impl_factory(consistency):
    def _impl(task, sub, level, theta0, out, plant):
        p = task['public']; tol = p['relative_tolerance']
        truth = task['hidden']['plant']
        worst = None
        for k in p['parameter_bounds']:        # 键集合已在 §1.2 校验为完全相等
            err = abs(sub['parameters'][k] / truth[k] - 1)
            if not math.isfinite(err):
                raise ValueError('真值不可用: ' + k)
            if not err <= tol:
                out['failure_reasons'].append('tolerance:' + k)
            if worst is None or err > worst[0]:
                worst = (err, k)
        u = (tol - worst[0]) / tol
        out.update(passed=not out['failure_reasons'], u_min=u, binding=worst[1],
                   margin=margin_of(u, p['margin']['scale_c']))
        if consistency:
            out['consistency'] = _consistency(task, sub, level, theta0)
    return _impl


def _consistency(task, sub, level, theta0):
    p = task['public']
    aux = dict(nrmse=None, passed=False, l3_calls=0, detail='')
    probe = dict(l3_calls=0, evaluations=[])
    try:
        r = simulate(probe, {**p['known'], **sub['parameters']}, p['scenario'], p['excitation'], level, theta0, trace=True)
        aux['l3_calls'] = probe['l3_calls']
        if r['status'] != 'ok':
            raise ValueError('仿真状态: ' + r['status'])
        series = r['series']; cols = p['columns']
        t = np.asarray(series['time_s'], dtype=float); data = np.asarray(p['data'], dtype=float)
        times = data[:, cols.index('time_s')]
        if len(t) < 2 or not np.all(np.isfinite(t)) or not np.all(np.diff(t) > 0) or times.min() < t[0] or times.max() > t[-1]:
            raise ValueError('轨迹时间覆盖不足；禁止外推')
        res = [(np.interp(times, t, np.asarray(series[ch], dtype=float)) - data[:, cols.index(ch)]) / sc
               for ch, sc in zip(p['consistency']['channels'], p['consistency']['scales'])]
        nrmse = float(np.sqrt(np.mean(np.square(res))))
        aux.update(nrmse=nrmse if math.isfinite(nrmse) else None,
                   passed=math.isfinite(nrmse) and nrmse <= p['consistency']['normalized_rmse_max'])
    except Exception as exc:
        aux['detail'] = f'{type(exc).__name__}: {exc}'
    return aux


def score(task, submission, level, theta0=0.0, *, consistency=False):
    out = guarded('F-EST', _impl_factory(consistency), task, submission, level, theta0)
    if consistency and 'consistency' in out:
        out['consistency_l3_calls'] = out['consistency'].pop('l3_calls')
    return out
