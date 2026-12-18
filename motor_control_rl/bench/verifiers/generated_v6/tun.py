"""F-TUN v6 单角度判分：§2 二值判定 + §3.1 裕量分（第 4 版 V18：graded 计分、其余只判不计）+ §6 失败原因 + §7 成本。
判分对 window / legacy 两种模式完全相同（§8.2），差别只在题面 limits、gain_bounds 与 margin.graded；不读 tuning_mode。"""
from .common import TUN_METRICS, TaskCorrupt, guarded, simulate, finite_metric, margin_of


def graded_metrics(public):
    """§3.1 V18/V28：public.margin.graded 必须是 JSON 列表（Python list；字符串、元组、对象、null 都不合法），元素是五个指标名之一的
    字符串，非空、无重复；否则任务损坏。在任何仿真之前校验（l3_calls=0）。"""
    g = public['margin']['graded']
    if (type(g) is not list or not g or not all(type(x) is str and x in TUN_METRICS for x in g)
            or len(set(g)) != len(g)):
        raise TaskCorrupt('public.margin.graded 非法（须为非空、无重复、元素为五个指标名的列表）')
    return frozenset(g)


def _impl(task, sub, level, theta0, out, plant):
    p = task['public']
    limits = p['limits']; guard = p['margin']['guard']; scale_c = p['margin']['scale_c']
    gains = {**p['default_gains'], **sub['gains']}
    graded = graded_metrics(p)
    scenarios = task['hidden']['scenarios']
    if type(scenarios) is not list or not scenarios:
        raise TaskCorrupt('hidden.scenarios 必须是非空列表')
    reasons = out['failure_reasons']
    undefined = False       # §3：margin=−1 且不计算 u
    all_ok = True
    best = None             # (u, metric)
    for scenario in scenarios:   # 每个工况都执行（成本确定）
        r = simulate(out, plant, scenario, {'gains': gains}, level, theta0)
        st = r['status']
        if st != 'ok':
            all_ok = False; undefined = True
            reasons.append({'physical_failure': 'physical_failure', 'infra_failure': 'infra_failure',
                            'rejected_input': 'env_rejected_input'}[st])
            continue
        thresholds = {
            'overshoot_percent': limits['overshoot_percent'],
            'settling_time_s': limits['settling_time_s'],
            'steady_state_error_rpm': abs(scenario['target_speed_rpm']) * limits['steady_state_error_fraction'],
            'peak_sampled_current_vector_a': limits['peak_sampled_current_vector_a'],
            'voltage_saturation_fraction': limits['voltage_saturation_fraction'],
        }
        raw = r.get('metrics') or {}
        for name in TUN_METRICS:
            v = finite_metric(r, name)
            not_reached = False
            if v is None and name == 'settling_time_s' and raw.get(name) is None:
                # §3.1 V14：status=ok 且调节时间为 null/键缺失 → 实测取上界 S_max = 该工况 duration_s
                v = float(scenario['duration_s']); not_reached = True
            if v is None:
                all_ok = False; undefined = True
                reasons.append('metric_missing:' + name)
                continue
            measured = abs(v) if name == 'steady_state_error_rpm' else v
            if not_reached:
                all_ok = False
                reasons.append('settling_not_reached')
            elif not measured <= thresholds[name]:
                all_ok = False
                reasons.append('threshold:' + name)
            u = (thresholds[name] - measured) / guard[name]
            # V18：graded 指标总参与取最小；其余只在 u<0（违反）时参与；V14 的 settling_not_reached 总参与
            if not (name in graded or u < 0 or not_reached):
                continue
            if best is None or u < best[0]:
                best = (u, name)
    out['passed'] = all_ok
    if undefined or best is None:
        out.update(margin=-1.0, u_min=None, binding=None)
    else:
        out.update(u_min=best[0], binding=best[1], margin=margin_of(best[0], scale_c))


def score(task, submission, level, theta0=0.0, *, plant=None):
    return guarded('F-TUN', _impl, task, submission, level, theta0, plant)
