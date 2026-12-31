"""独立判分公共层；只读取任务 schema，绝不导入解法。"""
import json
import math
import time
import resource
from pathlib import Path
import jsonschema

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = json.loads((ROOT / 'tasks/generators/schema_r2.json').read_text())
SCHEMAS = dict(zip(('F-TUN', 'F-DES', 'F-EST'), ('tuning_submission', 'design_submission', 'estimation_submission')))

class Rejected(ValueError):
    pass

def finite(v):
    try:
        return type(v) in (int, float) and math.isfinite(v)
    except (OverflowError, ValueError):
        return False

def parse(value, family, public):
    def pairs(items):
        obj = {}
        for k, v in items:
            if k in obj:
                raise Rejected('JSON 重复键: ' + k)
            obj[k] = v
        return obj
    def bad_constant(v):
        raise Rejected('JSON 非有限常量: ' + v)
    def walk(v):
        if type(v) is dict:
            if not v:
                raise Rejected('不允许空对象')
            for k, x in v.items():
                if type(k) is not str:
                    raise Rejected('键必须为字符串')
                walk(x)
        elif not finite(v):
            raise Rejected('叶值必须为有限数字，拒绝 bool、字符串、null、数组')
    try:
        if isinstance(value, str):
            value = json.loads(value, object_pairs_hook=pairs, parse_constant=bad_constant)
        walk(value)
        jsonschema.Draft202012Validator(SCHEMA['$defs'][SCHEMAS[family]]).validate(value)
    except Exception as exc:
        raise Rejected(str(exc).split('\n')[0]) from exc
    if family == 'F-TUN':
        values, bounds = value['gains'], public['gain_bounds']
    elif family == 'F-DES':
        values, bounds = value, public['submission_bounds']
    else:
        values, bounds = value['parameters'], public['parameter_bounds']
        if set(values) != set(bounds):
            raise Rejected('待估字段必须与 parameter_bounds 完全相等')
    for k, v in values.items():
        if k not in bounds or not bounds[k][0] <= v <= bounds[k][1]:
            raise Rejected('超出 public 字段集合或闭区间: ' + k)
    return value

def check(out, name, measured, threshold, passed, detail):
    out['checks'].append(dict(name=name, measured=measured, threshold=threshold, passed=bool(passed), detail=detail))

def metric(out, result, name, limit, prefix='', absolute=False):
    v = (result.get('metrics') or {}).get(name)
    valid = finite(v)
    measured = abs(v) if valid and absolute else v if valid else None
    passed = result.get('status') == 'ok' and valid and measured <= limit
    check(out, prefix+name, measured, limit, passed, '有限实测值须 ≤ 阈值；' + ('取绝对值；' if absolute else '') + '单位及统计窗口沿用环境契约')
    return passed, valid

def cpu():
    return sum(getattr(resource.getrusage(w), k) for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN) for k in ('ru_utime', 'ru_stime'))

def evaluate(plant, scenario, submission, level, trace=False):
    import fidelity
    # 仅使用正式接口；轨迹来自同一次计费仿真。
    kwargs = {'return_series': ['id_a', 'iq_a', 'speed_rpm']} if trace else {}
    result = fidelity.evaluate(plant, scenario, submission, level, **kwargs)
    return result, result.get('series') or {}

def run(out, plant, scenario, submission, level, trace=False):
    wall, start_cpu = time.perf_counter(), cpu()
    try:
        r, series = evaluate(plant, scenario, submission, level, trace)
    except Exception as exc:
        r = dict(status='infra_failure', reason=str(exc), wall_s=time.perf_counter()-wall, cpu_s=cpu()-start_cpu, compiled=False, l3_call=level=='L3')
        series = {}
    audit = {k:r.get(k) for k in ('status','wall_s','cpu_s','compiled','recompiled','cache_hit','l3_call','reason')}
    out['evaluations'].append(audit)
    out['l3_calls'] += int(r.get('l3_call',False))
    out['cost_cpu_s'] += r.get('cpu_s',0)
    return r, series

def guarded(family, implementation, task, submission, level):
    out = dict(passed=False, score=0., checks=[], level=level, evaluations=[], l3_calls=0, cost_cpu_s=0., reject_reason=None, status='ok')
    if family == 'F-EST':
        out['consistency'] = dict(nrmse=None, passed=False, detail='尚未评估')
    try:
        if level not in ('L1','L2','L3'):
            raise Rejected('level 只允许 L1/L2/L3')
        # v3: hidden_data 仅供可信调度器注册；不得解码引用或据此推断参数域。
        # 实际 plant 来自 task['hidden']，提交范围只服从 public 的显式边界。
        public = task['public']
        if public['family'] != family:
            raise Rejected('任务族不匹配')
        sub = parse(submission, family, public)
        check(out,'input',True,True,True,'JSON、schema、public 字段及闭区间校验通过')
        out['passed'] = bool(implementation(task, sub, level, out))
        statuses = [r['status'] for r in out['evaluations']]
        out['status'] = next((s for s in ('infra_failure','rejected_input','physical_failure') if s in statuses), 'ok')
        rejected = [r for r in out['evaluations'] if r['status'] == 'rejected_input']
        if rejected:
            out['reject_reason'] = '; '.join(r.get('reason') or '环境拒绝输入' for r in rejected)
    except Rejected as exc:
        out.update(status='rejected_input', reject_reason=str(exc))
        check(out,'input',None,'合法 JSON/schema/public',False,str(exc))
    except Exception as exc:
        out.update(status='infra_failure', passed=False)
        check(out,'infrastructure',None,'有效任务和环境契约',False,f'{type(exc).__name__}: {exc}')
    out['score'] = float(out['passed'])
    return out
