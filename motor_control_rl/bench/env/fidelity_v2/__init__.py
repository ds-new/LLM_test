"""保真阶梯 v2（路线 A，人类裁决 H13 / 总控 V44）——新增、非冻结，与阶梯 v1 并存。

级别：
  L1h = dq 平均逆变器 + 与 L3 **同一份**控制器（vendor pmsm_control.h，float32，0.94 限幅、速度环 10 分频、
        1 kHz 编码器差分 + IIR(0.25) 估速并用于解耦、1 拍角度前推、同一参数数组），同一 ISR 时序（周期中点采样、
        下一周期生效）与同一被控对象方程；去掉 PWM 开关纹波、死区、电流/母线 ADC 与编码器量化。
  L2h = L1h + 平均死区电压模型（每半周期按半周期起点相电流符号，与 L3 的二极管规则相同）。
  L1、L2、L3 = 原样转交冻结的 `fidelity.evaluate`（阶梯 v1，逐位不变）。

入口 `evaluate(plant, scenario, submission, level, *, theta0=0.0, return_series=None, strict=False, options=None)`
返回与冻结 `fidelity.evaluate` 相同结构的字典（status/reason/level/metrics/metadata/wall_s/cpu_s/compiled/cache_hit/
recompiled/l3_call[/series]）。L1h/L2h 的 `l3_call` 恒为 False。θ0 只对 L1h/L2h/L3 有意义；L1/L2 传非零 θ0 报
`rejected_input`（与 v6 规格 §1.2.6 一致）。L3 θ0≠0 不在本模块实现（见 tasks/generators_v6/runtime.py）。

`options`（只供消融实验，判分不得使用）：{'substeps': 每半周期 RK4 子步数（默认 2），
'quantize_current': bool, 'quantize_encoder': bool, 'quantize_bus': bool, 'deadtime': bool（覆盖级别默认）}。

编译产物：共享库，缓存在 `fidelity.native.CACHE_ROOT / 'v2-<摘要>'`（v6 runtime 的重定向对它同样生效）；
增益与电机参数在运行时传入，换增益不重新编译（只有 id_reference_a≠0 时按与 native.build 相同的文本替换另编一份）。
"""
import ctypes
import fcntl
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

_ENV = Path(__file__).resolve().parents[1]
if str(_ENV) not in sys.path:
    sys.path.insert(0, str(_ENV))
import fidelity  # noqa: E402  冻结（只读调用）
from fidelity import native  # noqa: E402
from pmsm_env.params import load_params, validated_plant  # noqa: E402
from pmsm_env.schema import GAIN_NAMES  # noqa: E402
from pmsm_env.execution import command  # noqa: E402

LADDER_VERSION = 'v2'
NEW_LEVELS = ('L1h', 'L2h')
V1_LEVELS = ('L0', 'L1', 'L2', 'L3')
LEVELS = V1_LEVELS + NEW_LEVELS
SOURCE = Path(__file__).with_name('l1h_sim.c')
COLUMNS = ('time_s', 'speed_reference_rpm', 'speed_rpm', 'id_a', 'iq_a', 'torque_nm', 'load_nm', 'ia_a', 'ib_a', 'ic_a',
           'duty_a', 'duty_b', 'duty_c', 'cmp_a', 'cmp_b', 'cmp_c', 'iq_ref_a', 'speed_estimate_rpm', 'vd_v', 'vq_v',
           'saturated', 'sector', 't1_s', 't2_s', 't0_s', 'id_integrator', 'iq_integrator', 'speed_integrator',
           'angle_rad', 'torque_cycle_mean_nm')
DEFAULT_SUBSTEPS = 2
PERIOD_S = 1e-4
_LOCK = threading.RLock()
_LIBS = {}


# ---------------- 控制器参数（与 native.build 同一构造） ----------------
def controller_parameters(config):
    """与 `fidelity.native._build` 第 74–76 行逐字等价：configuration.json 的 20 个参数，[6..12] 用增益覆盖，[13]=iq 限幅。"""
    parameters = json.loads((native.REFERENCE / 'configuration.json').read_text())['controller_parameters']
    for i, k in enumerate(GAIN_NAMES, 6):
        parameters[i] = config['gains'].get(k, parameters[i])
    parameters[13] = config.get('iq_reference_limit_a', 20.)
    return [float(x) for x in parameters]


def controller_header(config):
    """L3 编译用的控制器头文件字节（含 native.build 对 id_reference_a≠0 的同一文本替换）。"""
    files = {p.name: p.read_bytes() for p in [native.INCLUDE / 'pmsm_control.h', native.INCLUDE / 'pmsm_isr_adapter.h']}
    if config.get('id_reference_a', 0.) != 0:
        files['pmsm_control.h'] = files['pmsm_control.h'].replace(
            b'ed=-id', ('ed=' + repr(float(config['id_reference_a'])) + 'f-id').encode())
    return files


# ---------------- 编译与加载 ----------------
_COMPILER = {}
_BUILT = {}


def _compiler():
    """进程内记住编译器路径与版本串（native.build 每次都调 `clang --version`；这里只在首次调用）。"""
    with _LOCK:
        if 'id' not in _COMPILER:
            compiler = shutil.which('clang')
            if not compiler:
                raise ValueError('需要 clang')
            _COMPILER['id'] = (compiler, command([compiler, '--version']).stdout)
        return _COMPILER['id']


def build_library(config):
    """带进程内记忆的 _build_library：同一份源码字节与缓存根只做一次磁盘核对。"""
    key = (str(native.CACHE_ROOT), SOURCE.read_bytes(), tuple(sorted(controller_header(config).items())))
    with _LOCK:
        if key in _BUILT and _BUILT[key][0].is_file():
            return _BUILT[key][0], True
        path, hit = _build_library(config)
        _BUILT[key] = (path, hit)
        return path, hit


def _build_library(config):
    """编译（或命中缓存）L1h 共享库，返回路径。与 native.build 同一编译器与同一组浮点相关参数（FLAGS）。"""
    files = controller_header(config)
    files['l1h_sim.c'] = SOURCE.read_bytes()
    compiler, identity = _compiler()
    extra = ['-dynamiclib'] if sys.platform == 'darwin' else ['-shared', '-fPIC']
    digest = hashlib.sha256(repr((native.FLAGS, extra, identity, sys.platform, LADDER_VERSION)).encode()
                            + b''.join(k.encode() + v for k, v in sorted(files.items()))).hexdigest()
    root = Path(native.CACHE_ROOT)
    cache = root / ('v2-' + digest)
    lib = cache / ('l1h.dylib' if sys.platform == 'darwin' else 'l1h.so')
    manifest = cache / 'sha256.json'
    root.mkdir(parents=True, exist_ok=True)
    with _LOCK, (root / ('v2-' + digest + '.lock')).open('a') as lock:
        deadline = time.monotonic() + 60
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError('编译缓存锁等待超时')
                time.sleep(.02)
        if manifest.is_file():
            try:
                hashes = json.loads(manifest.read_text())
                if lib.name in hashes and all((cache / k).is_file() and not (cache / k).is_symlink()
                                              and hashlib.sha256((cache / k).read_bytes()).hexdigest() == v
                                              for k, v in hashes.items()):
                    return lib, True
            except (OSError, ValueError):
                pass
        with tempfile.TemporaryDirectory(prefix='v2-' + digest[:12] + '-', dir=root) as tmp:
            tmp = Path(tmp)
            for k, v in files.items():
                (tmp / k).write_bytes(v)
                (tmp / k).chmod(0o444)
            command([compiler, *native.FLAGS, *extra, str(tmp / 'l1h_sim.c'), '-lm', '-o', str(tmp / lib.name)])
            hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp.iterdir() if p.is_file()}
            cache.mkdir(exist_ok=True)
            manifest.unlink(missing_ok=True)
            for k in hashes:
                os.replace(tmp / k, cache / k)
            staged = tmp / 'sha256.json'
            staged.write_text(json.dumps(hashes))
            os.replace(staged, manifest)
        return lib, False


def _load(path):
    with _LOCK:
        key = str(path)
        if key not in _LIBS:
            lib = ctypes.CDLL(key)
            d = ctypes.POINTER(ctypes.c_double)
            lib.l1h_run.argtypes = [d, d, d, ctypes.c_int, ctypes.c_int, ctypes.c_int, d, d]
            lib.l1h_run.restype = ctypes.c_int
            lib.l1h_control_probe.argtypes = [d, d, d, d, d]
            lib.l1h_control_probe.restype = None
            _LIBS[key] = lib
        return _LIBS[key]


def _ptr(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def control_probe(config, u, state):
    """单步调用本库里编译的 pmsm_control_step（测试用：与 L3 的 adc-replay.csv 逐步对拍）。返回 (next_state[8], y[20])。"""
    lib = _load(build_library(config)[0])
    p = np.ascontiguousarray(controller_parameters(config), dtype=float)
    u = np.ascontiguousarray(u, dtype=float); s = np.ascontiguousarray(state, dtype=float)
    n = np.zeros(8); y = np.zeros(20)
    lib.l1h_control_probe(_ptr(u), _ptr(p), _ptr(s), _ptr(n), _ptr(y))
    return n, y


# ---------------- 仿真 ----------------
class PhysicalFailure(native.PhysicalFailure):
    pass


def _flags(level, options):
    o = options or {}
    unknown = set(o) - {'substeps', 'quantize_current', 'quantize_encoder', 'quantize_bus', 'deadtime'}
    if unknown:
        raise ValueError('未知 options: ' + ', '.join(sorted(unknown)))
    dead = o.get('deadtime', level == 'L2h')
    return (int(bool(dead)) | 2 * int(bool(o.get('quantize_current'))) | 4 * int(bool(o.get('quantize_encoder')))
            | 8 * int(bool(o.get('quantize_bus'))))


def simulate_l1h(config, plant, level, theta0=0.0, options=None):
    """config = fidelity.normalize 的输出。返回 (series dict, metadata, audit)。"""
    o = options or {}
    substeps = int(o.get('substeps', DEFAULT_SUBSTEPS))
    if not 1 <= substeps <= 64:
        raise ValueError('substeps 超范围')
    # 与 native.simulate_switching / native_sim.c 相同的参数检查（输入合法性两边一致）。
    native.validate({k: v for k, v in config.items()}, native.SWITCH_SCHEMA)
    cycles = round(config['duration_s'] / PERIOD_S)
    if abs(cycles * PERIOD_S - config['duration_s']) > 1e-10:
        raise ValueError('duration_s 必须为 100 us 整数倍')
    if config['duration_s'] / config['max_step_s'] > 20_000_000:
        raise ValueError('积分数量保护上限为 20000000（假设）')
    p = controller_parameters(config)
    if (1. - p[14]) * PERIOD_S / 4. < config['deadtime_s'] + .5e-6 - 1e-12:
        raise ValueError('Modulation/deadtime leaves less than 0.5 us ADC settling margin.')
    path, hit = build_library(config)
    lib = _load(path)
    plant6 = np.array([plant.rs_ohm, plant.ld_h, plant.lq_h, plant.psi_f_wb, plant.inertia_kgm2,
                       plant.friction_nm_per_rad_s], dtype=float)
    sc = np.array([config['vdc_v'], config['target_speed_rpm'], config['ramp_s'], config['load_torque_nm'],
                   config['load_time_s'], config['deadtime_s'], float(theta0), PERIOD_S], dtype=float)
    pa = np.ascontiguousarray(p, dtype=float)
    out = np.empty((cycles, len(COLUMNS))); summary = np.zeros(8)
    rc = lib.l1h_run(_ptr(pa), _ptr(plant6), _ptr(sc), cycles, substeps, _flags(level, options), _ptr(out), _ptr(summary))
    if rc != 0:
        raise ValueError(f'l1h_run 拒绝参数（返回 {rc}）')
    if not np.isfinite(out).all() or not np.isfinite(summary).all():
        raise PhysicalFailure('仿真产生非有限状态')
    # L3 的 control.csv 以 %.9g 写出时间列；这里同样取整，使调节时间等离散指标的时间刻度与 L3 逐位相同。
    out[:, 0] = np.array([float('%.9g' % t) for t in out[:, 0]])
    series = {k: out[:, i] for i, k in enumerate(COLUMNS)}
    series['electromagnetic_torque_nm'] = series['torque_cycle_mean_nm']
    series['voltage_saturated'] = series['saturated']
    energy = dict(zip(('input_energy_j', 'copper_loss_j', 'load_energy_j', 'friction_loss_j', 'stored_energy_j',
                       'energy_residual_j', 'peak_current_vector_a', 'peak_phase_current_a'), map(float, summary)))
    metadata = {'model': 'dq_average_l3_controller', 'ladder': LADDER_VERSION, 'level': level,
                'flags': _flags(level, options), 'substeps_per_half_period': substeps, 'theta0_rad': float(theta0),
                'energy': energy, 'controller_parameters': p,
                'saturation_semantics': '全部 ISR 指令的饱和比例（每周期一次），与 L3 相同口径',
                'kept': ['pmsm_control.h（同一份源码、同一参数数组）', 'T/2 采样 + 下一周期生效', 'CMP 计数量化',
                         '被控对象方程与 RK4', '负载在周期起点取值'],
                'removed': ['PWM 开关纹波'] + ([] if _flags(level, options) & 1 else ['死区'])
                           + [n for b, n in ((2, '电流 ADC 量化'), (4, '编码器量化'), (8, '母线 ADC 量化'))
                              if not _flags(level, options) & b]}
    return series, metadata, dict(compiled=not hit, cache_hit=hit)


def _extract(series, metadata, duration):
    # fidelity.extract 按 metadata.model=='switching' 选"ISR 标志均值"的饱和口径；L1h 的标志也是每 ISR 一次，与 L3 同口径。
    shim = {'series': series, 'metadata': {'model': 'switching', 'saturation_semantics': metadata['saturation_semantics']}}
    return fidelity.extract(shim, duration)


def evaluate(plant, scenario, submission, level, *, theta0=0.0, return_series=None, strict=False, options=None):
    if level in V1_LEVELS:
        if theta0 != 0.0:
            return _reject(level, theta0, 'θ0 只适用于 L1h/L2h/L3（L3 θ0≠0 见 tasks/generators_v6/runtime.py）')
        if options:
            return _reject(level, theta0, 'options 只适用于 L1h/L2h')
        kw = {'return_series': return_series} if return_series is not None else {}
        r = fidelity.evaluate(plant, scenario, submission, level, strict=strict, **kw)
        r['ladder'] = 'v1'
        r['theta0_rad'] = 0.0
        return r
    wall = time.perf_counter(); cpu = fidelity.cpu_time()
    audit = dict(compiled=False, cache_hit=False)
    status = 'ok'; reason = None; metrics = None; metadata = {}; accepted = False; series = None
    try:
        if level not in NEW_LEVELS:
            raise ValueError('未知保真级')
        if type(theta0) not in (int, float) or not math.isfinite(theta0):
            raise ValueError('theta0 必须是有限实数')
        if return_series is not None:
            if not isinstance(return_series, list) or any(
                    not isinstance(c, str) or c not in fidelity.SERIES_COLUMNS for c in return_series):
                raise ValueError('return_series 必须是白名单列名列表：' + ', '.join(fidelity.SERIES_COLUMNS))
        _flags(level, options)
        m = load_params()[0] if plant is None else validated_plant(plant)
        c = fidelity.normalize(scenario, submission)
        accepted = True
        s, metadata, a = simulate_l1h(c, m, level, theta0, options)
        audit.update(a)
        metrics = _extract(s, metadata, c['duration_s'])
        if return_series is not None:
            series = {col: s[col].tolist() for col in ('time_s', *return_series)}
    except Exception as exc:
        if strict:
            raise
        status = ('rejected_input' if not accepted and isinstance(exc, (ValueError, TypeError, KeyError))
                  else 'physical_failure' if isinstance(exc, (native.PhysicalFailure, FloatingPointError, OverflowError))
                  else 'infra_failure')
        reason = f'{type(exc).__name__}: {exc}'; metrics = None; series = None
    out = dict(status=status, reason=reason, level=level, metrics=metrics, metadata=metadata,
               wall_s=time.perf_counter() - wall, cpu_s=fidelity.cpu_time() - cpu,
               **audit, recompiled=audit['compiled'], l3_call=False, ladder='v2',
               theta0_rad=float(theta0) if accepted else theta0)
    if return_series is not None:
        out['series'] = series
    return out


def _reject(level, theta0, why):
    return dict(status='rejected_input', reason='ValueError: ' + why, level=level, metrics=None, metadata={},
                wall_s=0.0, cpu_s=0.0, compiled=False, cache_hit=False, recompiled=False, l3_call=False,
                ladder='v1', theta0_rad=theta0)


# 判分/奖励接入建议（见 reports/R2_v6_ladder_v2.md §4）：低保真级做成参数 lo_level ∈ {'L1','L1h'}；
# F-DES 的边界估计限幅系数 κ：L1=1.0，L1h/L2h/L2/L3=0.94。
KAPPA = {'L1': 1.0, 'L2': 0.94, 'L3': 0.94, 'L1h': 0.94, 'L2h': 0.94}
