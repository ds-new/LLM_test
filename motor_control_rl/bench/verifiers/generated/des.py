"""F-DES：双点动态可行边界，失败仿真也计费。"""
from .common import guarded, run, metric, check

def _score(task, sub, level, out):
    p = task['public']; low = sub['vdc_v']*(1-p['delta'])
    check(out,'lower_voltage_v',low,{'minimum':10},low>=10,'降低后的母线仍须 ≥ 10 V')
    if low < 10:
        return False
    feasible, evidence = [], []
    for label, voltage in [('V',sub['vdc_v']),('V_reduced',low)]:
        r, _ = run(out, task['hidden']['plant'], {**p['scenario'],'vdc_v':voltage}, {'gains':p['controller_gains']}, level)
        checks = [metric(out,r,'steady_state_error_rpm',abs(p['scenario']['target_speed_rpm'])*p['feasibility']['steady_state_error_fraction'],label+'/',True), metric(out,r,'peak_sampled_current_vector_a',p['feasibility']['peak_sampled_current_vector_a'],label+'/')]
        feasible.append(r['status']=='ok' and all(x[0] for x in checks))
        evidence.append(r['status']=='physical_failure' or (r['status']=='ok' and all(x[1] for x in checks)))
        check(out,label+'/status',r['status'],'ok 或低点 physical_failure',r['status']=='ok' or (label=='V_reduced' and r['status']=='physical_failure'),'输入拒绝和基础设施故障不能证明边界')
    passed = feasible[0] and evidence[1] and not feasible[1]
    check(out,'boundary',feasible,[True,False],passed,'原电压可行且降低后有物理不可行证据')
    return passed

def score(task, submission, level):
    return guarded('F-DES', _score, task, submission, level)
