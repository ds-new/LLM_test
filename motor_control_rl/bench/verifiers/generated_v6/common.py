"""v6 独立判分公共层（判卷人实现；唯一依据 GENERATORS_V6.md）。

只调用规格 §11.3 列出的可信端函数：tasks.generators_v6.runtime.evaluate / shifted_plant，
tasks.generators_v6.common.shift_ratios 与常量。不导入出题人的 scoring/baselines/_guard。
"""
import hashlib
import json
import math
import sys

sys.dont_write_bytecode = True

VERSION = 'r2m1-v6'
LEVELS = ('L1', 'L2', 'L3', 'L1h', 'L2h')   # 第 5 版：阶梯 v1（L1/L2/L3）+ 阶梯 v2（L1h/L2h）
STATUS_RANK = ('infra_failure', 'rejected_input', 'physical_failure', 'ok')   # §11.2：最坏在前
TUN_METRICS = ('overshoot_percent', 'settling_time_s', 'steady_state_error_rpm',
               'peak_sampled_current_vector_a', 'voltage_saturation_fraction')   # §3.1 表顺序（binding 并列时取靠前者）
TOP_KEY = {'F-TUN': 'gains', 'F-DES': 'vdc_v', 'F-EST': 'parameters'}


class Rejected(ValueError):
    """§1.2 输入解析失败（rejected_input）。"""


class TaskCorrupt(ValueError):
    """§1.2.7 / §1.2.8 任务对象损坏（infra_failure，不是提交的错）。"""


def canonical_dumps(x):
    """§8.7 的 dumps：ensure_ascii=False、sort_keys、紧凑分隔符、allow_nan=False；UTF-8 编码后取摘要。"""
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def public_digest(public):
    return hashlib.sha256(canonical_dumps(public).encode('utf-8')).hexdigest()


def check_public_digest(task):
    """§1.2.8：hidden.public_sha256 == SHA256(dumps(public))；缺失、类型不对、不等或 public 无法 dumps → 任务损坏。"""
    hidden = task['hidden']
    if type(hidden) is not dict or 'public_sha256' not in hidden:
        raise TaskCorrupt('hidden.public_sha256 缺失')
    want = hidden['public_sha256']
    try:
        got = public_digest(task['public'])
    except (TypeError, ValueError) as exc:          # 不可序列化 / 含 NaN 等
        raise TaskCorrupt(f'public 无法按 §8.7 序列化: {type(exc).__name__}') from exc
    if type(want) is not str or want != got:
        raise TaskCorrupt('hidden.public_sha256 与 SHA256(dumps(public)) 不等')


def finite_number(v):
    """§1.2.4：Python int/float（精确类型，拒绝 bool 及其他数值类型）且有限。"""
    if type(v) not in (int, float):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:      # 超大 int 转 float 溢出
        return False


def _pairs(items):
    obj = {}
    for k, v in items:
        if k in obj:
            raise Rejected('JSON 重复键: ' + k)
        obj[k] = v
    return obj


def _bad_constant(name):
    raise Rejected('JSON 非有限常量: ' + name)


def load_json(value):
    """§1.2.1（第 3.2 版 M1）：只接受两种 Python 类型——`str`（按 JSON 解析；拒绝重复键、NaN/Infinity、解析错误；
    不剥 BOM）或 `dict`（已解析对象，原样）。bytes、bytearray 及其他任何类型（含 dict/str 的子类）一律拒绝，不解码。"""
    if type(value) is str:
        try:
            return json.loads(value, object_pairs_hook=_pairs, parse_constant=_bad_constant)
        except Rejected:
            raise
        except Exception as exc:  # JSONDecodeError、RecursionError 等
            raise Rejected(f'JSON 解析错误: {type(exc).__name__}') from exc
    if type(value) is dict:
        return value
    raise Rejected(f'提交类型 {type(value).__name__} 不被接受（只收 str 或 dict）')


def _in_bounds(v, b):
    return finite_number(v) and b[0] <= v <= b[1]


def parse_submission(family, public, submission):
    """§1.2.1–1.2.5。返回规范化后的提交对象；失败抛 Rejected。"""
    value = load_json(submission)
    if type(value) is not dict:
        raise Rejected('顶层必须是对象')
    key = TOP_KEY[family]
    if list(value) != [key]:
        raise Rejected(f'顶层必须恰为 {{"{key}": ...}}')
    if family == 'F-DES':
        v = value['vdc_v']
        if not finite_number(v):
            raise Rejected('vdc_v 必须是有限数')
        if not _in_bounds(v, public['submission_bounds']['vdc_v']):
            raise Rejected('vdc_v 超出 submission_bounds')
        return {'vdc_v': v}
    inner = value[key]
    bounds = public['gain_bounds'] if family == 'F-TUN' else public['parameter_bounds']
    if type(inner) is not dict or not inner:
        raise Rejected(key + ' 必须是非空对象')
    for k, v in inner.items():
        if type(k) is not str or k not in bounds:
            raise Rejected(f'字段不在 public 边界中: {k!r}')
    if family == 'F-EST' and set(inner) != set(bounds):
        raise Rejected('parameters 键集合必须与 parameter_bounds 完全相等')
    for k, v in inner.items():
        if not finite_number(v):
            raise Rejected('叶值必须是有限数: ' + k)
        if not _in_bounds(v, bounds[k]):
            raise Rejected('超出闭区间: ' + k)
    return {key: dict(inner)}


def check_call(task, family, level, theta0):
    """§1.2.6：级别、初始角、版本。"""
    if level not in LEVELS:
        raise Rejected('level 只允许 L1/L2/L3/L1h/L2h')
    if not finite_number(theta0):
        raise Rejected('theta0 必须是有限实数')
    if level != 'L3' and theta0 != 0:          # §1.2.6 / V49：L1/L2/L1h/L2h 只接受 θ0 = 0
        raise Rejected(level + ' 不允许非零初始角')
    public = task['public']
    if public.get('version') != VERSION:
        raise Rejected('任务 version 不是 ' + VERSION)
    if public.get('family') not in TOP_KEY or public.get('family') != family:
        raise Rejected('public.family 不是三族之一或与评分族不一致')


def worst_status(statuses):
    for s in STATUS_RANK:
        if s in statuses:
            return s
    return 'ok'


def margin_of(u, scale_c):
    return math.tanh(u / scale_c)


def finite_metric(result, name):
    """必需指标：status=ok 且有限数（§1.4 不能编码为 0）。"""
    m = result.get('metrics') or {}
    v = m.get(name)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def new_result(family, level, theta0):
    out = dict(family=family, passed=False, margin=-1.0, u_min=None, binding=None, failure_reasons=[],
               status='ok', level=level, theta0_rad=theta0, l3_calls=0, consistency_l3_calls=0, evaluations=[])
    if family == 'F-DES':      # §11.2 B3：F-DES 恒输出这两个键；没有算出 V̂ 时都为 null
        out.update(des_vhat=None, des_sign_conflict=None)
    return out


def simulate(out, plant, scenario, submission, level, theta0, trace=False):
    """调用 §11.3 的 runtime.evaluate；异常记 infra_failure。成本按返回的 l3_call 计数（异常时无进程，记 0）。"""
    try:
        from tasks.generators_v6 import runtime
        r = runtime.evaluate(plant, scenario, submission, level, theta0=theta0, trace=trace)
        if not isinstance(r, dict) or r.get('status') not in ('ok', 'rejected_input', 'physical_failure', 'infra_failure'):
            raise RuntimeError('evaluate 返回结构异常')
    except Exception as exc:
        r = dict(status='infra_failure', reason=f'{type(exc).__name__}: {exc}', metrics=None, l3_call=False)
    out['l3_calls'] += int(bool(r.get('l3_call')))
    out['evaluations'].append({k: r.get(k) for k in ('status', 'reason', 'l3_call', 'cpu_s', 'wall_s', 'cache_hit')})
    return r


def finalize(out):
    # §6：去重并按 Unicode 码位排序；通过时为空（F-DES 边界估计失败而通过时为 ["boundary_estimate_missing"]）
    out['failure_reasons'] = sorted(set(out['failure_reasons']))
    if out['passed']:
        out['failure_reasons'] = [x for x in out['failure_reasons'] if x == 'boundary_estimate_missing']
    return out


def guarded(family, impl, task, submission, level, theta0, plant=None):
    """单角度判分外壳：§1.2 拒绝不仿真；可信对象异常记 infra_failure，不向调用者抛常规异常。"""
    out = new_result(family, level, theta0)
    try:
        check_call(task, family, level, theta0)
        sub = parse_submission(family, task['public'], submission)
    except Rejected as exc:
        out.update(status='rejected_input', failure_reasons=['rejected_input'], reject_reason=str(exc))
        return out
    except Exception as exc:  # 任务对象本身损坏
        out.update(status='infra_failure', failure_reasons=['infra_failure'], reject_reason=f'{type(exc).__name__}: {exc}')
        return out
    try:                      # §1.2.8：1–6 条通过后核对题面摘要；不符 → 任务损坏，不仿真，l3_calls=0
        check_public_digest(task)
    except Exception as exc:
        out.update(status='infra_failure', failure_reasons=['infra_failure'], reject_reason=f'{type(exc).__name__}: {exc}')
        return out
    try:
        impl(task, sub, level, theta0, out, task['hidden']['plant'] if plant is None else plant)
    except Exception as exc:
        out.update(passed=False, margin=-1.0, u_min=None, binding=None, status='infra_failure')
        if family == 'F-DES':
            out.update(des_vhat=None, des_sign_conflict=None)
        out['failure_reasons'].append('infra_failure')
        out['error'] = f'{type(exc).__name__}: {exc}'
    out['status'] = worst_status([e['status'] for e in out['evaluations']] + [out['status']])
    return finalize(out)
