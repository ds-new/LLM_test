"""保护带（V3）出题检查与生成缓存。只在可信端运行。"""
import hashlib
import hmac
import json
import os
import tempfile
import time
from pathlib import Path

from . import common as C


def reference_ok(task, submission, k, guard_units):
    """在 K 个固定角度上用 L3 判参考解：全部通过且最紧裕量 ≥ guard_units（保护带单位）。返回 (ok, 记录, l3次数)。"""
    from .scoring import score
    rec = []; calls = 0
    for th in task['public']['robust_acceptance']['initial_mechanical_angles_rad']:
        r = score(task, submission, 'L3', theta0=th)
        calls += r['l3_calls']
        rec.append(dict(theta0_rad=th, passed=r['passed'], u_min=r['u_min'], binding=r['binding'],
                        reasons=r['failure_reasons']))
        if not r['passed'] or r['u_min'] is None or r['u_min'] < guard_units:
            return False, rec, calls
    return True, rec, calls


class CacheError(RuntimeError):
    """生成缓存条目缺失校验信息、配置摘要不符或内容被改动。不静默返回、不静默重生成（规格 §8.7）。"""


BENCH = Path(__file__).resolve().parents[2]
# 影响题面/隐藏数据/保护带判定的全部源文件与数据文件（规格 §8.7 列出同一清单）。
CONFIG_FILES = ['tasks/generators_v6/common.py', 'tasks/generators_v6/tuning.py', 'tasks/generators_v6/design.py',
                'tasks/generators_v6/estimation.py', 'tasks/generators_v6/_guard.py', 'tasks/generators_v6/runtime.py',
                'tasks/generators_v6/scoring.py', 'tasks/generators/common.py', 'env/fidelity/__init__.py', 'env/fidelity/native.py',
                'env/pmsm_env/params.py', 'env/pmsm_env/metrics.py', 'env/pmsm_env/dq_model.py',
                'vendor/pmsm_m1/tools/native_sim.c', 'vendor/pmsm_svpwm_native/configuration.json',
                'vendor/pmsm_svpwm_native/tools/generated_parameters.h', 'vendor/pmsm_svpwm_native/PMSMDrive/Resources/Include/pmsm_control.h',
                'vendor/pmsm_svpwm_native/PMSMDrive/Resources/Include/pmsm_isr_adapter.h', 'vendor/pmsm_foc/identification/summary.json',
                'env/fidelity_v2/__init__.py', 'env/fidelity_v2/l1h_sim.c']   # 第 5 版 V51：阶梯 v2
CACHE_FORMAT = 'r2m1-v6-cache/1'


def config_digest():
    """生成器配置摘要：SHA256(dumps([VERSION, [[相对路径, SHA256(文件字节)], ...]]))。"""
    files = [[p, hashlib.sha256((BENCH / p).read_bytes()).hexdigest()] for p in CONFIG_FILES]
    return hashlib.sha256(C.dumps([C.VERSION, files]).encode()).hexdigest()


def _mac(task):
    return hmac.new(C._subkey(), ('cache|' + C.dumps(task)).encode(), hashlib.sha256).hexdigest()


def _verify(entry, ref, digest=None):
    if not isinstance(entry, dict) or entry.get('format') != CACHE_FORMAT or set(entry) != {'format', 'config_digest', 'mac', 'task'}:
        raise CacheError(f'缓存条目格式不符（旧版或损坏）：{ref}')
    if entry['config_digest'] != (digest or config_digest()):
        raise CacheError(f'缓存条目的生成器配置摘要与当前不符（陈旧缓存）：{ref}；请先 validate_generators.py --cache-clear')
    if not hmac.compare_digest(entry['mac'], _mac(entry['task'])):
        raise CacheError(f'缓存条目内容与带密钥摘要不符（被改动）：{ref}')
    t = entry['task']
    if t['public'].get('hidden_data') != 'trusted://r2v6/' + ref or t['hidden'].get('public_sha256') != C.public_digest(t['public']):
        raise CacheError(f'缓存条目的引用或题面摘要不符：{ref}')
    return t


def cached(ref):
    path = C.cache_dir() / (ref + '.json')
    if not path.exists():
        return None
    try:
        entry = json.loads(path.read_text())
    except ValueError as exc:
        raise CacheError(f'缓存条目不是合法 JSON：{ref}') from exc
    return _verify(entry, ref)


def check_all():
    """全量核对缓存目录：返回 {n, ok, errors:[(文件名, 原因)]}。"""
    d = C.cache_dir(); digest = config_digest(); out = dict(n=0, ok=0, errors=[], dir=str(d))
    for f in sorted(d.glob('*.json')) if d.exists() else []:
        out['n'] += 1
        try:
            _verify(json.loads(f.read_text()), f.stem, digest); out['ok'] += 1
        except Exception as exc:
            out['errors'].append([f.name, f'{type(exc).__name__}: {exc}'])
    return out


def clear_all():
    """删除当前命名空间缓存目录下的全部条目，返回删除数。"""
    d = C.cache_dir(); n = 0
    for f in d.glob('*.json') if d.exists() else []:
        f.unlink(); n += 1
    return n


def store(ref, task, cost):
    d = C.cache_dir(); d.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=d, delete=False) as f:
        f.write(C.dumps(dict(format=CACHE_FORMAT, config_digest=config_digest(), mac=_mac(task), task=task))); name = f.name
    os.replace(name, d / (ref + '.json'))
    log = os.environ.get('R2_V6_COST_LOG')
    if log:
        with open(log, 'a') as f:
            f.write(C.dumps(dict(ref=ref, time=time.time(), **cost)) + '\n')
