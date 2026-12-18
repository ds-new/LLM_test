"""v6 判卷人测试夹具。快速测试用手工题面 + 替身 evaluate（不仿真）；慢测试（mark slow）在树副本里真实运行 L3。"""
import copy
import math
import os
import sys
import tempfile
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
BENCH = Path(__file__).resolve().parents[3]
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

from tasks.generators_v6 import tuning, design, common as G  # noqa: E402
from tasks.generators_v6 import runtime  # noqa: E402

TUN_SCEN = dict(vdc_v=400, target_speed_rpm=700.0, ramp_s=.15, load_torque_nm=5.0, load_time_s=.4, duration_s=.8,
                iq_reference_limit_a=18, deadtime_s=1e-6, max_step_s=2e-6)
DES_SCEN = dict(target_speed_rpm=800.0, ramp_s=.25, load_torque_nm=15.0, load_time_s=.4, duration_s=1.0,
                iq_reference_limit_a=20, deadtime_s=1e-6, max_step_s=2e-6)
PLANT = {k: v for k, v in G.NOMINAL.items() if k in G.FIELDS}


def seal(task):
    """可信端出题时写入的题面摘要（§1.2.8/§8.7），用判卷器自己的 dumps 计算。测试改了 public 后要重新 seal。"""
    from verifiers.generated_v6.common import public_digest
    task['hidden']['public_sha256'] = public_digest(task['public'])
    return task


def pytest_configure(config):
    config.addinivalue_line('markers', 'slow: 真实 L3 仿真（需在树副本里运行，R2_RUNTIME_DIR 指到副本内）')


@pytest.fixture(scope='session', autouse=True)
def _test_secret():
    """未设 R2_SECRET_PATH 时生成临时测试密钥（绝不读取真实密钥）。"""
    if os.environ.get('R2_SECRET_PATH'):
        yield; return
    d = tempfile.mkdtemp(prefix='v6ver_secret_')
    path = Path(d) / 'r2_secret'; path.write_bytes(os.urandom(32)); path.chmod(0o600)
    os.environ['R2_SECRET_PATH'] = str(path)
    yield


@pytest.fixture
def tun_task():
    p = tuning.public_fields(3, dict(G.NOMINAL), dict(TUN_SCEN), .06)
    p['hidden_data'] = 'trusted://r2v6/' + '0' * 64
    return seal({'public': p, 'hidden': dict(plant=dict(PLANT), scenarios=[dict(TUN_SCEN)],
                                             scoring=dict(kind='tuning_v6', limits=p['limits']))})


@pytest.fixture
def des_task():
    p = design.public_fields(1, dict(G.NOMINAL), dict(DES_SCEN))
    p['hidden_data'] = 'trusted://r2v6/' + '0' * 64
    return seal({'public': p, 'hidden': dict(plant=dict(PLANT), scoring=dict(kind='minimum_bus_v6', delta=p['delta']))})


@pytest.fixture
def est_task():
    fields = ['rs_ohm', 'lq_h', 'psi_f_wb', 'inertia_kgm2']
    p = G.base('F-EST', 3)
    p.update(parameter_bounds={k: [G.NOMINAL[k] * .4, G.NOMINAL[k] * 2.4] for k in fields}, relative_tolerance=.10,
             margin=dict(scale_c=G.EST_SCALE_C, formula='…'), hidden_data='trusted://r2v6/' + '0' * 64)
    truth = {k: G.NOMINAL[k] * 1.1 for k in fields}
    return seal({'public': p, 'hidden': dict(plant=truth, scoring=dict(kind='estimation_v6', fields=fields, relative_tolerance=.10))})


class Fake:
    """替身 runtime.evaluate：按 (vdc_v, θ0) 查表返回结果；记录每次调用。"""
    def __init__(self, table=None, default=None):
        self.table = table or {}; self.default = default; self.calls = []

    def __call__(self, plant, scenario, submission, level, *, theta0=0.0, trace=False):
        self.calls.append(dict(plant=copy.deepcopy(plant), scenario=dict(scenario), submission=copy.deepcopy(submission),
                               level=level, theta0=theta0, trace=trace))
        key = (scenario.get('vdc_v'), theta0)
        spec = self.table.get(key, self.table.get(theta0, self.default))
        if callable(spec):
            spec = spec(plant, scenario, submission, level, theta0, trace)
        r = dict(status='ok', reason=None, metrics=None, l3_call=(level == 'L3'), cpu_s=0.0, wall_s=0.0, theta0_rad=theta0)
        r.update(copy.deepcopy(spec))
        if r['status'] == 'rejected_input':
            r['l3_call'] = False
        if not trace:
            r.pop('series', None)
        return r


@pytest.fixture
def fake(monkeypatch):
    f = Fake()
    monkeypatch.setattr(runtime, 'evaluate', f)
    return f


def tun_metrics(overshoot=3.0, settling=.40, sse=-.5, current=10.0, sat=0.0):
    return dict(status='ok', metrics=dict(overshoot_percent=overshoot, settling_time_s=settling, steady_state_error_rpm=sse,
                                          peak_sampled_current_vector_a=current, voltage_saturation_fraction=sat,
                                          mean_speed_rpm=699.5))


def des_point(feasible=True, vhat=190.0, target=800.0, level='L3', status='ok', n_ratio=1.0, missing=False):
    """V̂ 由构造的末段指令电压决定：|v| = V̂·κ/√3，n̄ = target·n_ratio（n_ratio<1 时 V̂ 再乘 1/n_ratio）。"""
    kappa = 1.0 if level == 'L1' else .94
    vmag = vhat * kappa / math.sqrt(3)
    t = [i * 1e-4 for i in range(1, 10001)]   # 0.0001 … 1.0 s
    series = dict(time_s=t, vd_v=[-vmag * .6] * len(t), vq_v=[vmag * .8] * len(t), speed_rpm=[target * n_ratio] * len(t),
                  id_a=[0.0] * len(t), iq_a=[0.0] * len(t))
    if status != 'ok':
        return dict(status=status, metrics=None, series=None)
    m = dict(steady_state_error_rpm=0.5 if feasible else 50.0, peak_sampled_current_vector_a=20.0)
    if missing:
        m['steady_state_error_rpm'] = None
    return dict(status='ok', metrics=m, series=series)
