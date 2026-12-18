"""保真阶梯 v2（env/fidelity_v2）测试：控制器等价性证据、v1 委托逐位不变、接口与数值性质。

所有编译与运行产物写到 tmp_path（猴补 native.VENDOR / native.CACHE_ROOT / fidelity.VENDOR），不写工作树。
"""
import json
import math
import re

import numpy as np
import pytest

import fidelity
from fidelity import native
import fidelity_v2 as V

TUN_SCENARIO = dict(vdc_v=300., target_speed_rpm=-700., ramp_s=.12, load_torque_nm=-4., load_time_s=.2,
                    duration_s=.3, deadtime_s=1e-6, max_step_s=2e-6, iq_reference_limit_a=14.)
GAINS = {'kp_d_v_per_a': 2.4, 'kp_q_v_per_a': 2.6, 'ki_current_v_per_a_s': 110., 'current_tracking_per_s': 900.,
         'kp_speed_a_per_rad_s': 1.8, 'ki_speed_a_per_rad': 60., 'speed_tracking_per_s': 120.}
PLANT = {'rs_ohm': .13, 'ld_h': .0029, 'lq_h': .0027, 'psi_f_wb': .27, 'inertia_kgm2': .02}
KEYS = ('overshoot_percent', 'settling_time_s', 'peak_sampled_current_vector_a', 'steady_state_error_rpm',
        'voltage_saturation_fraction', 'mean_speed_rpm', 'speed_rmse_rpm')


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    vendor = tmp_path / 'vendor'
    vendor.mkdir()
    monkeypatch.setattr(native, 'VENDOR', vendor)
    monkeypatch.setattr(native, 'CACHE_ROOT', vendor / 'fidelity_cache')
    monkeypatch.setattr(fidelity, 'VENDOR', vendor)
    V._BUILT.clear()
    yield vendor


def _config(scenario=TUN_SCENARIO, gains=GAINS, **extra):
    return fidelity.normalize({**scenario, **extra}, {'gains': gains})


def _replay(path):
    a = np.genfromtxt(path, delimiter=',', names=True)
    u = np.column_stack([a[k] for k in ('ia_adc', 'ib_adc', 'ic_adc', 'encoder_rad', 'ref_rad_s', 'bus_adc', 'enable')])
    s = np.column_stack([a[f's{j}'] for j in range(8)])
    y = np.column_stack([a[f'y{j}'] for j in range(20)])
    return u, s, y


@pytest.mark.parametrize('id_ref', [0.0, -2.5])
def test_controller_bitwise_equal_to_l3_replay(isolated, id_ref):
    """同一份 pmsm_control.h 在 L1h 库里的编译结果，对 L3 记录的每个 ISR 输入（含状态）给出逐位相同的输出与下一状态。"""
    config = {**_config(), 'id_reference_a': id_ref}
    out = isolated / 'fidelity_runs' / f'replay{id_ref}'
    out.parent.mkdir(parents=True, exist_ok=True)
    plant = fidelity.validated_plant(PLANT)
    native.simulate_switching(out, _plant=plant, **{k: v for k, v in config.items()})
    u, s, y = _replay(out / 'adc-replay.csv')
    assert len(u) == round(config['duration_s'] / 1e-4)
    mismatches = 0
    for k in range(len(u)):
        n, yy = V.control_probe(config, u[k], s[k])
        if k + 1 < len(u) and not np.array_equal(n, s[k + 1]):
            mismatches += 1
        if not np.array_equal(yy, y[k]):
            mismatches += 1
    assert mismatches == 0


@pytest.mark.parametrize('id_ref', [0.0, -2.5])
def test_parameter_array_and_header_identical_to_l3_build(isolated, id_ref):
    """L1h 运行时传入的 20 个控制参数 = L3 编译进 generated_parameters.h 的 CONTROL_PARAMETERS（逐位）；控制器头文件字节相同。"""
    config = {**_config(), 'id_reference_a': id_ref}
    exe, _ = native.build({**config, '_plant': fidelity.validated_plant(PLANT)})
    text = (exe.parent / 'generated_parameters.h').read_text()
    arr = re.search(r'CONTROL_PARAMETERS\[20\]=\{([^}]*)\}', text).group(1).split(',')
    assert [float(x) for x in arr] == V.controller_parameters(config)
    for name, data in V.controller_header(config).items():
        assert (exe.parent / name).read_bytes() == data
    lib, _ = V.build_library(config)
    for name, data in V.controller_header(config).items():
        assert (lib.parent / name).read_bytes() == data


def test_v1_levels_delegate_bitwise():
    for level in ('L0', 'L1', 'L2'):
        a = V.evaluate(PLANT, TUN_SCENARIO, {'gains': GAINS}, level)
        b = fidelity.evaluate(PLANT, TUN_SCENARIO, {'gains': GAINS}, level)
        assert a['status'] == b['status'] == 'ok'
        assert json.dumps(a['metrics'], sort_keys=True, default=str) == json.dumps(b['metrics'], sort_keys=True, default=str)
        assert a['ladder'] == 'v1'


def test_v1_l3_delegate_bitwise():
    a = V.evaluate(PLANT, TUN_SCENARIO, {'gains': GAINS}, 'L3')
    b = fidelity.evaluate(PLANT, TUN_SCENARIO, {'gains': GAINS}, 'L3')
    assert a['metrics'] == b['metrics'] and a['l3_call'] and b['l3_call']


def test_rejections_and_flags():
    sub = {'gains': GAINS}
    assert V.evaluate(PLANT, TUN_SCENARIO, sub, 'L1', theta0=0.1)['status'] == 'rejected_input'
    assert V.evaluate(PLANT, TUN_SCENARIO, sub, 'L1', options={'substeps': 2})['status'] == 'rejected_input'
    for level, kw in [('L1x', {}), ('L1h', {'theta0': float('nan')}), ('L1h', {'theta0': True}),
                      ('L1h', {'options': {'bogus': 1}}), ('L1h', {'return_series': ['secret']})]:
        r = V.evaluate(PLANT, TUN_SCENARIO, sub, level, **kw)
        assert r['status'] == 'rejected_input' and r['l3_call'] is False and r['metrics'] is None
    bad = V.evaluate(PLANT, {**TUN_SCENARIO, 'duration_s': .30005}, sub, 'L1h')
    assert bad['status'] == 'rejected_input'
    huge = V.evaluate(PLANT, TUN_SCENARIO, {'gains': {'kp_speed_a_per_rad_s': 2e4}}, 'L1h')
    assert huge['status'] == 'rejected_input'


def test_l1h_basic_properties():
    sub = {'gains': GAINS}
    a = V.evaluate(PLANT, TUN_SCENARIO, sub, 'L1h', return_series=['speed_rpm'])
    b = V.evaluate(PLANT, TUN_SCENARIO, sub, 'L1h')
    assert a['status'] == 'ok' and a['l3_call'] is False and a['ladder'] == 'v2'
    assert a['metrics'] == b['metrics']                                   # 确定性
    assert len(a['series']['time_s']) == 3000 and a['series']['time_s'][-1] == .3
    e = a['metadata']['energy']
    assert abs(e['energy_residual_j']) <= 1e-6 * max(1., abs(e['input_energy_j']))
    assert '死区' in a['metadata']['removed'] and '死区' not in V.evaluate(PLANT, TUN_SCENARIO, sub, 'L2h')['metadata']['removed']
    fine = V.evaluate(PLANT, TUN_SCENARIO, sub, 'L1h', options={'substeps': 8})
    for k in KEYS:
        if a['metrics'][k] is not None:
            assert abs(a['metrics'][k] - fine['metrics'][k]) <= 1e-6 * max(1., abs(fine['metrics'][k])), k


def test_l1h_theta0_nearly_invariant():
    """平均模型无量化：初始角只通过 float32 控制器运算起作用，指标差在 1e-3 量级以下。"""
    sub = {'gains': GAINS}
    base = V.evaluate(PLANT, TUN_SCENARIO, sub, 'L1h')['metrics']
    for th in (math.pi / 36, math.pi / 18, 1.0):
        m = V.evaluate(PLANT, TUN_SCENARIO, sub, 'L1h', theta0=th)['metrics']
        assert abs(m['overshoot_percent'] - base['overshoot_percent']) < 1e-3
        assert abs(m['peak_sampled_current_vector_a'] - base['peak_sampled_current_vector_a']) < 1e-3


def test_l1h_tracks_l3_without_deadtime_and_l2h_tracks_l3():
    """闭环证据：L1h ≈ L3(死区 0)（剩余差 = PWM 纹波 + 量化），L2h ≈ L3；两者都远近于 L1(v1)。"""
    sub = {'gains': GAINS}
    l3 = V.evaluate(PLANT, TUN_SCENARIO, sub, 'L3')['metrics']
    l3d0 = V.evaluate(PLANT, {**TUN_SCENARIO, 'deadtime_s': 0.0}, sub, 'L3')['metrics']
    l1h = V.evaluate(PLANT, TUN_SCENARIO, sub, 'L1h')['metrics']
    l2h = V.evaluate(PLANT, TUN_SCENARIO, sub, 'L2h')['metrics']
    l1 = V.evaluate(PLANT, TUN_SCENARIO, sub, 'L1')['metrics']
    assert abs(l1h['overshoot_percent'] - l3d0['overshoot_percent']) < 0.15
    assert abs(l1h['peak_sampled_current_vector_a'] - l3d0['peak_sampled_current_vector_a']) < 0.3
    assert abs(l2h['overshoot_percent'] - l3['overshoot_percent']) < 0.15
    assert abs(l2h['peak_sampled_current_vector_a'] - l3['peak_sampled_current_vector_a']) < 0.3
    assert abs(l1['overshoot_percent'] - l3['overshoot_percent']) > 3 * abs(l2h['overshoot_percent'] - l3['overshoot_percent'])


def test_quantization_ablation_flags_change_result():
    sub = {'gains': GAINS}
    a = V.evaluate(PLANT, TUN_SCENARIO, sub, 'L1h')
    q = V.evaluate(PLANT, TUN_SCENARIO, sub, 'L1h', options={'quantize_current': True, 'quantize_encoder': True,
                                                              'quantize_bus': True})
    assert q['status'] == 'ok' and q['metrics']['overshoot_percent'] != a['metrics']['overshoot_percent']
    assert q['metadata']['flags'] == 14 and a['metadata']['flags'] == 0


def test_l1h_does_not_recompile_for_new_gains():
    sub = {'gains': GAINS}
    V.evaluate(PLANT, TUN_SCENARIO, sub, 'L1h')
    r = V.evaluate(PLANT, TUN_SCENARIO, {'gains': {**GAINS, 'kp_speed_a_per_rad_s': 2.2}}, 'L1h')
    assert r['compiled'] is False
