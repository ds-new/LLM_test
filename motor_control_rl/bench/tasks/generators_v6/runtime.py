"""v6 可信端仿真适配（只在可信端导入；策略不可读）。

- 运行目录：R2_RUNTIME_DIR（必须位于 bench 根内，冻结 native.py 用 relative_to(VENDOR.parent) 记录产物），
  缺省 <bench>/runtime。编译缓存在 <运行目录>/cache。
- evaluate(...)：L0–L2 与 θ0=0 的 L3 直接调用冻结的 fidelity.evaluate（不改冻结文件）。
- θ0≠0 的 L3：冻结 evaluate 不暴露初始角，这里用同一冻结 native.build 产物、同一命令行，只追加 native_sim.c
  的第 6 个参数（初始机械角，native_sim.c:50），指标提取复用冻结 fidelity.extract。θ0=0 时与冻结 evaluate
  逐位相同（tests/test_v6_runtime.py 验证）。状态分类与冻结 evaluate 相同。
- 成本口径：每次 L3 进程运行计 1 次 L3 调用（l3_call=True），与是否命中编译缓存无关。
"""
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.dont_write_bytecode = True
BENCH = Path(__file__).resolve().parents[2]
if str(BENCH / 'env') not in sys.path:
    sys.path.insert(0, str(BENCH / 'env'))
import numpy as np  # noqa: E402
import fidelity  # noqa: E402
from fidelity import native  # noqa: E402
from pmsm_env.params import validated_plant, load_params  # noqa: E402
from pmsm_env.execution import command  # noqa: E402

LOCK = threading.RLock()
SERIES = ['id_a', 'iq_a', 'speed_rpm', 'vd_v', 'vq_v']


def runtime_root():
    root = Path(os.environ.get('R2_RUNTIME_DIR') or (BENCH / 'runtime'))
    if not Path(os.path.abspath(root)).is_relative_to(BENCH):
        raise ValueError(f'R2_RUNTIME_DIR 必须位于 bench 根 {BENCH} 之内：{root}')
    root.mkdir(parents=True, exist_ok=True)
    return root


class _Redirect:
    """临时把冻结模块的输出路径指到运行目录（与 v5 runtime.run 相同的做法）。"""
    def __enter__(self):
        LOCK.acquire()
        self.old = fidelity.VENDOR, native.CACHE_ROOT
        root = runtime_root()
        fidelity.VENDOR = root
        native.CACHE_ROOT = root / 'cache'
        return root

    def __exit__(self, *exc):
        fidelity.VENDOR, native.CACHE_ROOT = self.old
        LOCK.release()
        return False


def _angle_l3(plant, scenario, submission, theta0, trace):
    """θ0≠0 的 L3；与 fidelity.evaluate 的 L3 分支逐步对应。"""
    from fidelity.native import PhysicalFailure, simulate_switching  # noqa: F401
    wall = time.perf_counter(); cpu = fidelity.cpu_time()
    audit = dict(compiled=False, cache_hit=False)
    status = 'ok'; reason = None; metrics = None; metadata = {}; accepted = False; series = None
    try:
        if not (isinstance(theta0, (int, float)) and np.isfinite(theta0)):
            raise ValueError('theta0 必须是有限实数')
        m = load_params()[0] if plant is None else validated_plant(plant)
        c = fidelity.normalize(scenario, submission)
        accepted = True
        args = {k: v for k, v in c.items()}
        native.validate(args, native.SWITCH_SCHEMA)
        config = {**native.DEFAULTS, **args}
        exe, hit = native.build({**config, '_plant': m}, None)
        audit.update(compiled=not hit, cache_hit=hit)
        root = fidelity.VENDOR / 'fidelity_runs'; root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            out = Path(tmp) / 'run'; out.mkdir()
            command([str(exe), str(out), str(config['max_step_s'] * 1e6), str(config['deadtime_s'] * 1e6),
                     str(config['target_speed_rpm']), str(config['vdc_v']), repr(float(theta0))], timeout=30)
            a = np.atleast_1d(np.genfromtxt(out / 'control.csv', delimiter=',', names=True))
            if any(not np.isfinite(a[k]).all() for k in a.dtype.names):
                raise PhysicalFailure('仿真产生非有限状态')
            s = {k: a[k] for k in a.dtype.names}
            s['electromagnetic_torque_nm'] = a['torque_cycle_mean_nm']
            s['voltage_saturated'] = a['saturated']
            r = {'series': s, 'metadata': {'model': 'switching',
                 'saturation_semantics': '全部 ISR 指令的饱和比例（每周期一次）；并非实际施加电压饱和'}}
            metrics = fidelity.extract(r, c['duration_s'])
            metadata = dict(r['metadata'], theta0_rad=float(theta0), build_key=exe.parent.name)
            if trace:
                series = {col: s[col].tolist() for col in ('time_s', *SERIES)}
    except Exception as exc:  # 与冻结 evaluate 相同的分类
        status = ('rejected_input' if not accepted and isinstance(exc, (ValueError, TypeError, KeyError))
                  else 'physical_failure' if isinstance(exc, (native.PhysicalFailure, FloatingPointError, OverflowError))
                  else 'infra_failure')
        reason = f'{type(exc).__name__}: {exc}'; metrics = None; series = None
    out = dict(status=status, reason=reason, level='L3', metrics=metrics, metadata=metadata,
               wall_s=time.perf_counter() - wall, cpu_s=fidelity.cpu_time() - cpu,
               **audit, recompiled=audit['compiled'], l3_call=accepted, theta0_rad=float(theta0) if accepted else theta0)
    if trace:
        out['series'] = series
    return out


def evaluate(plant, scenario, submission, level, *, theta0=0.0, trace=False):
    """可信端统一入口。θ0 只对 L3 有意义；L1/L2/L1h/L2h 传入非零 θ0 视为调用错误（判分层先拒绝，V49）。
    L1h/L2h（阶梯 v2）转交 env/fidelity_v2.evaluate（编译缓存同样落在运行目录的 cache 下）。"""
    if level in ('L1h', 'L2h'):
        if theta0 != 0.0:
            raise ValueError('θ0 只适用于 L3')
        import fidelity_v2
        with _Redirect():
            r = fidelity_v2.evaluate(plant, scenario, submission, level, theta0=0.0, return_series=SERIES if trace else None)
            r['theta0_rad'] = 0.0
            return _floats(r)
    with _Redirect():
        if level != 'L3' or theta0 == 0.0:
            if theta0 != 0.0:
                raise ValueError('θ0 只适用于 L3')
            kw = {'return_series': SERIES} if trace else {}
            r = fidelity.evaluate(plant, scenario, submission, level, **kw)
            r['theta0_rad'] = 0.0
            return _floats(r)
        return _floats(_angle_l3(plant, scenario, submission, theta0, trace))


def _floats(r):
    """L2：指标统一为 Python float（numpy 标量、int 转 float；None 保持；bool 与其他类型原样）。"""
    m = r.get('metrics')
    if isinstance(m, dict):
        for k, v in list(m.items()):
            if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)):
                m[k] = float(v)
    return r


def shifted_plant(plant, shift):
    """参数偏移切片：plant 的副本，shift 中每个字段乘以比例；plant 缺该字段时先取 bench 标称（load_params，与仿真缺省相同，A16）。"""
    from dataclasses import asdict
    nominal = asdict(load_params()[0])
    out = dict(plant)
    for k, ratio in shift.items():
        if k not in nominal:
            raise KeyError('偏移字段不是电机参数: ' + k)
        out[k] = out.get(k, nominal[k]) * ratio
    return out
