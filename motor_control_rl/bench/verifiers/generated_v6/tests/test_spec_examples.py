"""规格 §4.3 的全部算例（F-TUN A–D、F-DES 三个电压点）。不仿真。"""
import math

import pytest

from verifiers.generated_v6 import robust_score, score
from .conftest import tun_metrics, des_point

A0, A1, A2 = 0.0, 0.08726646259971647, 0.17453292519943295
SUB = {'gains': {'kp_speed_a_per_rad_s': 1.0}}

CASES = {
    'A': ([tun_metrics(3.76), tun_metrics(3.80), tun_metrics(3.86)], [0.4, 0.2, -0.1], 0.166667, True, 0.0554985, False, -0.0333210, True,
          ['angle_inconsistent']),
    'B': ([tun_metrics(3.80), tun_metrics(3.86), tun_metrics(3.89)], [0.2, -0.1, -0.25], -0.05, False, -0.0166651, False, -0.0831410, True,
          ['angle_inconsistent', 'mean_margin_negative', 'threshold:overshoot_percent']),
    'C': ([tun_metrics(3.60, settling=.53), tun_metrics(3.70), tun_metrics(3.65)], [0.666667, 0.7, 0.95], 0.772222, True, 0.251869, True, 0.218635,
          True, []),
    'D': ([tun_metrics(3.0), tun_metrics(3.0), dict(status='physical_failure', metrics=None)], [4.2, 4.2, None], None, False, -1.0, False, -1.0, True,
          ['angle_inconsistent', 'physical_failure']),
}


def close(a, b, tol=5e-6):
    return a is None and b is None or (a is not None and b is not None and abs(a - b) <= tol * max(1, abs(b)))


@pytest.mark.parametrize('name', list(CASES))
def test_tun_examples(name, tun_task, fake):
    per, us, u_mean, rp, rm, ap, am, single, reasons = CASES[name]
    angles = tun_task['public']['robust_acceptance']['initial_mechanical_angles_rad']
    assert [round(a, 15) for a in angles] == [round(a, 15) for a in (A0, A1, A2)]
    fake.table = dict(zip(angles, per))
    r = robust_score(tun_task, SUB)
    assert [x['u_min'] is None if u is None else close(x['u_min'], u) for x, u in zip(r['per_angle'], us)] == [True] * 3
    assert close(r['u_mean'], u_mean)
    assert r['robust_passed'] is rp and close(r['robust_margin'], rm)
    assert r['allpass_passed'] is ap and close(r['allpass_margin'], am)
    assert r['single']['passed'] is single and r['single']['theta0_rad'] == 0.0
    assert r['failure_reasons'] == reasons
    assert r['l3_calls'] == 3 and [c['theta0'] for c in fake.calls] == angles
    if name == 'C':
        assert r['per_angle'][0]['binding'] == 'settling_time_s'
        assert all(x['binding'] == 'overshoot_percent' for x in r['per_angle'][1:])


DES_CASES = [  # (V, V' 可行?, 期望 u, 期望 margin, 期望 passed, binding)
    (200.0, False, 5.26316, 0.941873, True, None),
    (195.0, False, 2.63158, 0.705010, True, 'high'),
    (215.0, True, -1.84211, -0.546961, False, 'low'),
]


@pytest.mark.parametrize('V,low_feasible,u,m,passed,binding', DES_CASES)
def test_des_examples(V, low_feasible, u, m, passed, binding, des_task, fake):
    des_task['public']['delta'] = 0.10
    Vr = V * 0.9
    fake.table = {(V, 0.0): des_point(True, 190.0), (Vr, 0.0): des_point(low_feasible, 190.0)}
    r = score(des_task, {'vdc_v': V}, 'L3')
    assert r['passed'] is passed and close(r['u_min'], u) and close(r['margin'], m)
    assert close(r['des_vhat'], 190.0, 1e-9) and r['des_sign_conflict'] is False
    if binding:
        assert r['binding'] == binding
    assert r['l3_calls'] == 2
    assert r['failure_reasons'] == ([] if passed else ['low_point_feasible'])
    rob = robust_score(des_task, {'vdc_v': V})
    assert rob['robust_passed'] is passed is rob['allpass_passed'] is rob['single']['passed']
    assert rob['robust_margin'] == rob['single']['margin'] and rob['l3_calls'] == 2


def test_des_example_215_sign_conflict(des_task, fake):
    """§4.3：V=215 若两点判定却通过 → 截为 u=0（另报 des_sign_conflict）。"""
    des_task['public']['delta'] = 0.10
    fake.table = {(215.0, 0.0): des_point(True, 190.0), (215.0 * (1 - 0.10), 0.0): des_point(False, 190.0)}
    r = score(des_task, {'vdc_v': 215.0}, 'L3')
    assert r['passed'] and r['u_min'] == 0.0 and r['margin'] == 0.0 and r['des_sign_conflict'] is True
    assert r['u_raw'] == pytest.approx(-1.84211, abs=1e-5)
    rob = robust_score(des_task, {'vdc_v': 215.0})
    assert rob['u_mean'] == 0.0 and rob['robust_passed'] is True and rob['failure_reasons'] == []


def test_des_window_mid_max(des_task, fake):
    """§3.2 说明：最大可能 u 在窗口中点，约 δ/(2−δ)/g。"""
    d = des_task['public']['delta']; vhat = 190.0
    V = 2 * vhat / (2 - d)
    fake.table = {(V, 0.0): des_point(True, vhat), (V * (1 - d), 0.0): des_point(False, vhat)}
    r = score(des_task, {'vdc_v': V}, 'L3')
    assert r['u_min'] == pytest.approx(d / (2 - d) / 0.01, rel=1e-9)
    assert math.isclose(r['u_min'], (V / vhat - 1) / .01, rel_tol=1e-9)
