"""F-TUN：同一次仿真的全部动态指标必须通过。"""
from .common import guarded, run, metric, check

def _score(task, sub, level, out):
    p = task['public']
    gains = {**p['default_gains'], **sub['gains']}
    results = []
    for i, scenario in enumerate(task['hidden'].get('scenarios', [p['scenario']])):
        r, _ = run(out, task['hidden']['plant'], scenario, {'gains':gains}, level)
        check(out,f'{i}/status',r['status'],'ok',r['status']=='ok','仿真必须完成')
        limits = p['limits']
        for name in ('overshoot_percent','settling_time_s','peak_sampled_current_vector_a','voltage_saturation_fraction'):
            results.append(metric(out,r,name,limits[name],f'{i}/')[0])
        results.append(metric(out,r,'steady_state_error_rpm',abs(scenario['target_speed_rpm'])*limits['steady_state_error_fraction'],f'{i}/',True)[0])
    return bool(results) and all(results)

def score(task, submission, level):
    return guarded('F-TUN', _score, task, submission, level)
