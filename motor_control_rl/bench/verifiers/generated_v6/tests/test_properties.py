"""性质测试（不仿真）：拒绝路径、单调性、边界、并列规则、成本确定、输出字段、偏移切片、训练角轮换。"""
import copy
import hashlib
import math

import pytest

from tasks.generators_v6 import common as G
from verifiers.generated_v6 import robust_score, score, shift_score, training_angle, aggregate
from verifiers.generated_v6.common import TUN_METRICS
from .conftest import tun_metrics, des_point, PLANT, seal

SINGLE_FIELDS = {'passed', 'margin', 'u_min', 'binding', 'failure_reasons', 'status', 'level', 'theta0_rad', 'l3_calls'}
ROBUST_FIELDS = {'robust_passed', 'robust_margin', 'u_mean', 'allpass_passed', 'allpass_margin', 'single', 'per_angle',
                 'angles', 'l3_calls', 'failure_reasons'}
GOOD = {'F-TUN': {'gains': {'kp_speed_a_per_rad_s': 1.0}}, 'F-DES': {'vdc_v': 200.0}}


def task_of(family, tun_task, des_task, est_task):
    return {'F-TUN': tun_task, 'F-DES': des_task, 'F-EST': est_task}[family]


# ---------------- §1.2 拒绝：不发起仿真、l3_calls=0、margin=−1 ----------------
BAD_TUN = [None, [], True, 1, 'not json', '{"gains":{"kp_d_v_per_a":1,"kp_d_v_per_a":2}}', '{"gains":{"kp_d_v_per_a":NaN}}',
           '{"gains":{"kp_d_v_per_a":Infinity}}', '{"gains":{"kp_d_v_per_a":-Infinity}}', '{"gains":{"kp_d_v_per_a":1e400}}',
           {'gains': {}}, {'gains': []}, {'gains': {'unknown': 1}}, {'gains': {'kp_d_v_per_a': 1}, 'extra': 0},
           {'gains': {'kp_d_v_per_a': True}}, {'gains': {'kp_d_v_per_a': '1'}}, {'gains': {'kp_d_v_per_a': None}},
           {'gains': {'kp_d_v_per_a': [1]}}, {'gains': {'kp_d_v_per_a': {'x': 1}}}, {'gains': {'kp_d_v_per_a': float('nan')}},
           {'gains': {'kp_d_v_per_a': -1e-12}}, {'gains': {'kp_d_v_per_a': 300.0000001}}, {'gains': {'kp_d_v_per_a': 10 ** 400}},
           {'Gains': {'kp_d_v_per_a': 1}}, {}, '{"gains":{"kp_d_v_per_a":1}', '{"gains":{"kp_d_v_per_a":1}} x',
           {'gains': {'id_reference_a': 1}}]
BAD_DES = [{'vdc_v': 9.99}, {'vdc_v': 600.01}, {'vdc_v': True}, {'vdc_v': '200'}, {'vdc_v': None}, {'vdc_v': [200]},
           {'vdc_v': 200, 'extra': 1}, {'vdc_v': float('inf')}, '{"vdc_v":200,"vdc_v":300}', {'vdc': 200}, {'vdc_v': {'x': 1}}]
BAD_EST_KEYS = ['missing', 'extra', 'empty', 'bool', 'nan', 'out']


@pytest.mark.parametrize('sub', BAD_TUN)
def test_tun_rejects_without_sim(sub, tun_task, fake):
    for lvl in ('L1', 'L3'):
        r = score(tun_task, sub, lvl)
        assert r['status'] == 'rejected_input' and r['failure_reasons'] == ['rejected_input']
        assert r['passed'] is False and r['margin'] == -1.0 and r['u_min'] is None and r['l3_calls'] == 0
    rob = robust_score(tun_task, sub)
    assert rob['l3_calls'] == 0 and not rob['robust_passed'] and not rob['allpass_passed'] and rob['robust_margin'] == -1.0
    assert rob['allpass_margin'] == -1.0 and rob['single']['passed'] is False and rob['failure_reasons'] == ['rejected_input']
    assert len(rob['per_angle']) == 1
    assert fake.calls == []


@pytest.mark.parametrize('sub', BAD_DES)
def test_des_rejects_without_sim(sub, des_task, fake):
    r = score(des_task, sub, 'L2'); rob = robust_score(des_task, sub)
    assert r['status'] == 'rejected_input' and r['margin'] == -1 and rob['l3_calls'] == 0 and fake.calls == []


@pytest.mark.parametrize('kind', BAD_EST_KEYS)
def test_est_rejects(kind, est_task, fake):
    truth = est_task['hidden']['plant']; b = est_task['public']['parameter_bounds']
    sub = {'parameters': dict(truth)}
    if kind == 'missing':
        sub['parameters'].pop('rs_ohm')
    elif kind == 'extra':
        sub['parameters']['ld_h'] = 0.003
    elif kind == 'empty':
        sub['parameters'] = {}
    elif kind == 'bool':
        sub['parameters']['rs_ohm'] = True
    elif kind == 'nan':
        sub['parameters']['rs_ohm'] = float('nan')
    elif kind == 'out':
        sub['parameters']['rs_ohm'] = b['rs_ohm'][1] * 1.0001
    r = score(est_task, sub, 'L1')
    assert r['status'] == 'rejected_input' and r['margin'] == -1 and r['l3_calls'] == 0 and fake.calls == []


@pytest.mark.parametrize('family', ['F-TUN', 'F-DES', 'F-EST'])
@pytest.mark.parametrize('level,theta0', [('L0', 0.0), ('L4', 0.0), ('l3', 0.0), (None, 0.0), ('L1', 0.1), ('L2', -0.1),
                                          ('L3', float('nan')), ('L3', float('inf')), ('L3', True)])
def test_call_rejection(family, level, theta0, tun_task, des_task, est_task, fake):
    t = task_of(family, tun_task, des_task, est_task)
    sub = GOOD.get(family) or {'parameters': dict(est_task['hidden']['plant'])}
    r = score(t, sub, level, theta0)
    assert r['status'] == 'rejected_input' and r['margin'] == -1 and r['l3_calls'] == 0 and fake.calls == []


@pytest.mark.parametrize('family', ['F-TUN', 'F-DES', 'F-EST'])
def test_version_rejection(family, tun_task, des_task, est_task, fake):
    t = copy.deepcopy(task_of(family, tun_task, des_task, est_task)); t['public']['version'] = 'r2m1-v5'
    sub = GOOD.get(family) or {'parameters': dict(est_task['hidden']['plant'])}
    assert score(t, sub, 'L3')['status'] == 'rejected_input'
    assert robust_score(t, sub)['l3_calls'] == 0 and fake.calls == []


def test_bounds_closed(tun_task, des_task, est_task, fake):
    fake.default = tun_metrics()
    gb = tun_task['public']['gain_bounds']
    assert score(tun_task, {'gains': {k: gb[k][0] for k in gb}}, 'L1')['status'] == 'ok'
    assert score(tun_task, {'gains': {k: gb[k][1] for k in gb}}, 'L1')['status'] == 'ok'
    assert score(tun_task, {'gains': {'kp_d_v_per_a': 0}}, 'L1')['status'] == 'ok'          # int 允许
    fake.default = des_point(False)
    assert score(des_task, {'vdc_v': 600}, 'L1')['status'] == 'ok'
    b = est_task['public']['parameter_bounds']
    assert score(est_task, {'parameters': {k: v[0] for k, v in b.items()}}, 'L1')['status'] == 'ok'
    assert score(est_task, '{"parameters":%s}' % str({k: v[1] for k, v in b.items()}).replace("'", '"'), 'L1')['status'] == 'ok'


# ---------------- F-TUN 合并增益、工况、θ0 透传 ----------------
def test_tun_merges_defaults(tun_task, fake):
    fake.default = tun_metrics()
    r = score(tun_task, '{"gains":{"kp_q_v_per_a":7.5}}', 'L3', 0.17)
    c = fake.calls[0]
    assert c['submission'] == {'gains': {**tun_task['public']['default_gains'], 'kp_q_v_per_a': 7.5}}
    assert c['scenario'] == tun_task['hidden']['scenarios'][0] and c['plant'] == tun_task['hidden']['plant']
    assert c['level'] == 'L3' and c['theta0'] == 0.17 and r['theta0_rad'] == 0.17 and r['l3_calls'] == 1
    assert SINGLE_FIELDS <= set(r)


# ---------------- 单调性与边界 ----------------
@pytest.mark.parametrize('metric,lo,hi', [('overshoot_percent', 0.0, 8.0), ('settling_time_s', 0.0, 1.0), ('steady_state_error_rpm', -20, 0),
                                          ('peak_sampled_current_vector_a', 0, 40), ('voltage_saturation_fraction', 0, .3)])
def test_tun_monotone(metric, lo, hi, tun_task, fake):
    base = dict(overshoot=0.0, settling=0.0, sse=0.0, current=0.0, sat=0.0)
    key = {'overshoot_percent': 'overshoot', 'settling_time_s': 'settling', 'steady_state_error_rpm': 'sse',
           'peak_sampled_current_vector_a': 'current', 'voltage_saturation_fraction': 'sat'}[metric]
    prev = None
    xs = [lo + (hi - lo) * i / 50 for i in range(51)]
    if metric == 'steady_state_error_rpm':
        xs = xs[::-1]       # |误差| 递增
    for x in xs:
        fake.default = tun_metrics(**{**base, key: x})
        r = score(tun_task, GOOD['F-TUN'], 'L1')
        assert (r['u_min'] >= 0) == r['passed'] and -1 <= r['margin'] <= 1   # |u|≳55 时 tanh 在浮点下饱和为 ±1（歧义 A11）
        assert r['margin'] == pytest.approx(math.tanh(r['u_min'] / 3.0), abs=0)
        if prev is not None:
            assert r['u_min'] <= prev[0] and r['margin'] <= prev[1]
        prev = (r['u_min'], r['margin'])


def test_tun_threshold_exact(tun_task, fake):
    L = tun_task['public']['limits']
    fake.default = tun_metrics(L['overshoot_percent'], L['settling_time_s'], -7.0, 25, L['voltage_saturation_fraction'])
    r = score(tun_task, GOOD['F-TUN'], 'L2')
    assert r['passed'] and r['u_min'] == 0.0 and r['margin'] == 0.0 and r['failure_reasons'] == []
    fake.default = tun_metrics(L['overshoot_percent'] + 1e-12)
    r = score(tun_task, GOOD['F-TUN'], 'L2')
    assert not r['passed'] and r['u_min'] < 0 and r['failure_reasons'] == ['threshold:overshoot_percent']
    fake.default = tun_metrics(sse=7.000001)
    r = score(tun_task, GOOD['F-TUN'], 'L2')
    assert r['failure_reasons'] == ['threshold:steady_state_error_rpm'] and r['binding'] == 'steady_state_error_rpm'


def test_tun_multi_threshold_and_guard_from_public(tun_task, fake):
    tun_task['public']['margin']['guard']['overshoot_percent'] = 0.4
    tun_task['public']['margin']['scale_c'] = 2.0
    seal(tun_task)
    fake.default = tun_metrics(4.04, settling=.60, current=26.0)
    r = score(tun_task, GOOD['F-TUN'], 'L1')
    assert r['failure_reasons'] == ['threshold:overshoot_percent', 'threshold:peak_sampled_current_vector_a', 'threshold:settling_time_s']
    assert r['u_min'] == pytest.approx(-4.0) and r['binding'] == 'settling_time_s'
    assert r['margin'] == pytest.approx(math.tanh(-2.0))


@pytest.mark.parametrize('bad', ['absent', None, float('nan'), float('inf'), True, 'x'])
@pytest.mark.parametrize('metric', TUN_METRICS)
def test_tun_metric_missing(bad, metric, tun_task, fake):
    r0 = tun_metrics(); r0['metrics'][metric] = bad
    if bad == 'absent':
        del r0['metrics'][metric]
    fake.default = r0
    r = score(tun_task, GOOD['F-TUN'], 'L3')
    assert not r['passed']
    if metric == 'settling_time_s' and bad in ('absent', None):
        # §3.1 V14：按上界 duration_s 计有限负裕量
        assert r['failure_reasons'] == ['settling_not_reached'] and r['binding'] == 'settling_time_s'
        assert r['u_min'] == pytest.approx((0.54 - 0.8) / 0.015) and r['u_min'] == pytest.approx(-17.333, abs=1e-3)
        assert r['margin'] == pytest.approx(math.tanh(r['u_min'] / 3))
    else:
        assert r['margin'] == -1 and r['u_min'] is None and r['binding'] is None
        assert r['failure_reasons'] == ['metric_missing:' + metric]


def test_tun_v14_uses_scenario_duration_and_min(tun_task, fake):
    tun_task['hidden']['scenarios'][0]['duration_s'] = 0.6
    m = tun_metrics(4.5); m['metrics']['settling_time_s'] = None
    fake.default = m
    r = score(tun_task, GOOD['F-TUN'], 'L1')
    assert r['u_min'] == pytest.approx(min((0.54 - 0.6) / 0.015, (3.84 - 4.5) / 0.2))      # -4 < -3.3：调节绑定
    assert r['binding'] == 'settling_time_s' and not r['passed']
    assert r['failure_reasons'] == ['settling_not_reached', 'threshold:overshoot_percent']


def test_missing_metric_lists_other_thresholds(tun_task, fake):
    m = tun_metrics(4.5, current=30.0); m['metrics']['voltage_saturation_fraction'] = float('nan'); m['metrics']['settling_time_s'] = None
    fake.default = m
    r = score(tun_task, GOOD['F-TUN'], 'L3')
    assert r['u_min'] is None and r['margin'] == -1 and r['binding'] is None
    assert r['failure_reasons'] == ['metric_missing:voltage_saturation_fraction', 'settling_not_reached',
                                    'threshold:overshoot_percent', 'threshold:peak_sampled_current_vector_a']
    assert r['failure_reasons'] == sorted(r['failure_reasons'])


def test_all_scenarios_simulated_after_failure(tun_task, fake):
    for v in (250, 300):
        tun_task['hidden']['scenarios'].append(dict(tun_task['hidden']['scenarios'][0], vdc_v=v))
    fake.table = {(400, 0.0): dict(status='physical_failure'), (250, 0.0): dict(status='infra_failure'), (300, 0.0): tun_metrics(5.0)}
    r = score(tun_task, GOOD['F-TUN'], 'L3')
    assert [c['scenario']['vdc_v'] for c in fake.calls] == [400, 250, 300] and r['l3_calls'] == 3
    assert r['failure_reasons'] == ['infra_failure', 'physical_failure', 'threshold:overshoot_percent'] and r['status'] == 'infra_failure'


def test_unknown_family_and_corrupt_task(tun_task, fake):
    t = copy.deepcopy(tun_task); t['public']['family'] = 'F-XYZ'
    assert score(t, GOOD['F-TUN'], 'L1')['status'] == 'rejected_input'
    assert robust_score(t, GOOD['F-TUN'])['failure_reasons'] == ['rejected_input']
    t = copy.deepcopy(tun_task); del t['public']['gain_bounds']
    r = score(t, GOOD['F-TUN'], 'L1')
    assert r['status'] == 'infra_failure' and r['failure_reasons'] == ['infra_failure'] and r['u_min'] is None and r['l3_calls'] == 0
    t = copy.deepcopy(tun_task); del t['hidden']['scenarios']
    r = score(t, GOOD['F-TUN'], 'L3')
    assert r['status'] == 'infra_failure' and r['failure_reasons'] == ['infra_failure'] and r['margin'] == -1
    assert robust_score('not a task', GOOD['F-TUN'])['failure_reasons'] == ['infra_failure']
    for mutate in ('delete', 'empty', 'nan', 'not_list', 'bool'):
        t = copy.deepcopy(tun_task); ra = t['public']['robust_acceptance']
        if mutate == 'delete':
            del t['public']['robust_acceptance']
        else:
            ra['initial_mechanical_angles_rad'] = {'empty': [], 'nan': [0.0, float('nan')], 'not_list': 0.0, 'bool': [True]}[mutate]
        r = robust_score(t, GOOD['F-TUN'])
        # §4.2 第 3.1 版：角度无法确定 → infra_failure，per_angle=[]、angles=[]，single 为不仿真记录
        assert r['failure_reasons'] == ['infra_failure'] and r['per_angle'] == [] and r['angles'] == [] and r['l3_calls'] == 0
        assert r['robust_passed'] is False and r['allpass_passed'] is False and r['robust_margin'] == -1 and r['allpass_margin'] == -1
        assert r['u_mean'] is None and r['single']['status'] == 'infra_failure' and r['single']['theta0_rad'] == 0
        assert r['single']['u_min'] is None and r['single']['l3_calls'] == 0 and 'des_vhat' not in r['single']
        assert shift_score(t, GOOD['F-TUN'])['failure_reasons'] == ['infra_failure']
    assert fake.calls == []
    # B4：仿真阶段才发现损坏 → K 个角度都走一遍
    t = copy.deepcopy(tun_task); del t['hidden']['scenarios']
    r = robust_score(t, GOOD['F-TUN'])
    assert len(r['per_angle']) == 3 and all(x['status'] == 'infra_failure' for x in r['per_angle']) and r['l3_calls'] == 0


def test_des_keys_null_without_vhat(des_task, tun_task, est_task, fake):
    """§11.2 B3：F-DES 恒输出 des_vhat/des_sign_conflict，没有算出 V̂ 时两者都是 null；其他族不输出。"""
    cases = [('rejected', {'vdc_v': True}, None), ('below10', {'vdc_v': 10.0}, None),
             ('hard_V', {'vdc_v': 200.0}, dict(status='physical_failure')), ('infra', {'vdc_v': 200.0}, dict(status='infra_failure'))]
    for name, sub, default in cases:
        fake.default = default
        for r in (score(des_task, sub, 'L3'), robust_score(des_task, sub)['single']):
            assert 'des_vhat' in r and r['des_vhat'] is None and r['des_sign_conflict'] is None, name
    t = copy.deepcopy(des_task); del t['public']['robust_acceptance']
    r = robust_score(t, {'vdc_v': 200.0})['single']
    assert r['des_vhat'] is None and r['des_sign_conflict'] is None
    fake.default = tun_metrics()
    assert 'des_vhat' not in score(tun_task, GOOD['F-TUN'], 'L1') and 'des_sign_conflict' not in score(tun_task, GOOD['F-TUN'], 'L1')
    assert 'des_vhat' not in score(est_task, {'parameters': dict(est_task['hidden']['plant'])}, 'L1')


def test_robust_pass_keeps_informational_codes():
    a = aggregate('F-TUN', 3.0, [0, 1, 2], [_r(1.0), _r(1.0), _r(-0.5, reasons=['threshold:overshoot_percent'])])
    assert a['robust_passed'] and a['failure_reasons'] == ['angle_inconsistent']
    a = aggregate('F-DES', 3.0, [0], [_r(0.0, passed=True, reasons=['boundary_estimate_missing'])])
    assert a['robust_passed'] and a['failure_reasons'] == ['boundary_estimate_missing']


def test_consistency_l3_calls_field(tun_task, des_task, est_task, fake):
    fake.default = tun_metrics()
    assert score(tun_task, GOOD['F-TUN'], 'L3')['consistency_l3_calls'] == 0
    assert score(des_task, {'vdc_v': 10.0}, 'L3')['consistency_l3_calls'] == 0
    assert score(est_task, {'parameters': dict(est_task['hidden']['plant'])}, 'L3')['consistency_l3_calls'] == 0


@pytest.mark.parametrize('status,code', [('physical_failure', 'physical_failure'), ('infra_failure', 'infra_failure'),
                                         ('rejected_input', 'env_rejected_input')])
def test_tun_env_status(status, code, tun_task, fake):
    fake.default = dict(status=status, metrics=None)
    r = score(tun_task, GOOD['F-TUN'], 'L3')
    assert r['status'] == status and r['failure_reasons'] == [code] and r['margin'] == -1 and not r['passed']
    assert r['l3_calls'] == (0 if status == 'rejected_input' else 1)


def test_evaluate_exception_is_infra(tun_task, des_task, monkeypatch):
    from tasks.generators_v6 import runtime
    def boom(*a, **k):
        raise ValueError('R2_RUNTIME_DIR 不在 bench 内')
    monkeypatch.setattr(runtime, 'evaluate', boom)
    r = score(tun_task, GOOD['F-TUN'], 'L3')
    assert r['status'] == 'infra_failure' and r['failure_reasons'] == ['infra_failure'] and r['margin'] == -1
    r = score(des_task, GOOD['F-DES'], 'L3')
    assert r['failure_reasons'] == ['infra_failure@V', 'infra_failure@V_reduced'] and r['status'] == 'infra_failure'


def test_tun_multi_scenario_min(tun_task, fake):
    s2 = dict(tun_task['hidden']['scenarios'][0], vdc_v=250, target_speed_rpm=-800.0)
    tun_task['hidden']['scenarios'].append(s2)
    fake.table = {(400, 0.0): tun_metrics(3.0), (250, 0.0): tun_metrics(3.0, sse=7.9)}
    r = score(tun_task, GOOD['F-TUN'], 'L3')
    assert r['passed'] and r['l3_calls'] == 2 and r['binding'] == 'steady_state_error_rpm'
    assert r['u_min'] == pytest.approx((8.0 - 7.9) / 0.05)


def test_status_precedence(tun_task, fake):
    s2 = dict(tun_task['hidden']['scenarios'][0], vdc_v=250)
    tun_task['hidden']['scenarios'].append(s2)
    fake.table = {(400, 0.0): dict(status='physical_failure'), (250, 0.0): dict(status='rejected_input')}
    r = score(tun_task, GOOD['F-TUN'], 'L1')
    assert r['status'] == 'rejected_input' and r['failure_reasons'] == ['env_rejected_input', 'physical_failure']
    fake.table = {(400, 0.0): dict(status='infra_failure'), (250, 0.0): dict(status='rejected_input')}
    assert score(tun_task, GOOD['F-TUN'], 'L1')['status'] == 'infra_failure'


# ---------------- F-DES ----------------
def test_des_below_10V(des_task, fake):
    d = des_task['public']['delta']
    r = score(des_task, {'vdc_v': 10.0}, 'L3')
    assert r['failure_reasons'] == ['lower_voltage_below_10V'] and r['l3_calls'] == 0 and r['margin'] == -1 and fake.calls == []
    rob = robust_score(des_task, {'vdc_v': 10.0})
    assert rob['l3_calls'] == 0 and rob['u_mean'] is None and not rob['robust_passed']
    assert rob['failure_reasons'] == ['lower_voltage_below_10V']
    V = 10 / (1 - d)
    if V * (1 - d) >= 10:
        fake.default = des_point(False)
        assert score(des_task, {'vdc_v': V}, 'L3')['l3_calls'] == 2


@pytest.mark.parametrize('hi,lo,passed,reasons,margin_defined', [
    (dict(status='physical_failure'), dict(status='physical_failure'), False, ['physical_failure@V'], False),
    ('feasible', dict(status='physical_failure'), True, [], True),
    ('feasible', dict(status='infra_failure'), False, ['infra_failure@V_reduced'], False),
    ('feasible', dict(status='rejected_input'), False, ['env_rejected_input@V_reduced'], False),
    ('feasible', 'missing', False, ['metric_missing@V_reduced'], False),
    ('missing', 'infeasible', False, ['metric_missing@V'], False),
    ('infeasible', 'infeasible', False, ['high_point_infeasible'], True),
    ('infeasible', 'feasible', False, ['high_point_infeasible', 'low_point_feasible'], True),
    (dict(status='infra_failure'), 'infeasible', False, ['infra_failure@V'], False),
    (dict(status='rejected_input'), 'feasible', False, ['env_rejected_input@V', 'low_point_feasible'], False),
])
def test_des_two_point_matrix(hi, lo, passed, reasons, margin_defined, des_task, fake):
    def mk(x):
        return {'feasible': des_point(True), 'infeasible': des_point(False), 'missing': des_point(True, missing=True)}.get(x, x) \
            if isinstance(x, str) else dict(x, metrics=None)
    V = 200.0; Vr = V * (1 - des_task['public']['delta'])
    fake.table = {(V, 0.0): mk(hi), (Vr, 0.0): mk(lo)}
    r = score(des_task, {'vdc_v': V}, 'L3', 0.0)
    assert r['passed'] is passed and r['failure_reasons'] == reasons
    assert (r['u_min'] is not None) is margin_defined and (r['margin'] > -1) is margin_defined
    assert [c['vdc_v'] for c in (x['scenario'] for x in fake.calls)] == [V, Vr]      # 两次都执行
    assert [c['trace'] for c in fake.calls] == [True, False]
    assert all(c['submission'] == {'gains': des_task['public']['controller_gains']} for c in fake.calls)
    if margin_defined:
        assert (r['u_min'] >= 0) if passed else (r['u_min'] <= 0)


@pytest.mark.parametrize('level,kappa', [('L1', 1.0), ('L2', .94), ('L3', .94)])
def test_des_kappa_and_speed_factor(level, kappa, des_task, fake):
    V = 230.0; Vr = V * (1 - des_task['public']['delta'])
    hi = des_point(True, 200.0, level=level)
    # 末段平均转速只有目标的 0.8：V̂ 再乘 1/0.8
    hi['series']['speed_rpm'] = [800.0 * .8] * len(hi['series']['time_s'])
    fake.table = {(V, 0.0): hi, (Vr, 0.0): des_point(False)}
    r = score(des_task, {'vdc_v': V}, level)
    assert r['des_vhat'] == pytest.approx(200.0 / .8, rel=1e-12)
    # 末段转速超过目标：max(1, ·) 不缩小 V̂
    hi['series']['speed_rpm'] = [900.0] * len(hi['series']['time_s'])
    assert score(des_task, {'vdc_v': V}, level)['des_vhat'] == pytest.approx(200.0, rel=1e-12)


def test_des_window_semantics(des_task, fake):
    """窗口 start<t≤T：T=min(duration, 末时刻)；窗口外的样本不影响 V̂。"""
    V = 230.0; Vr = V * (1 - des_task['public']['delta'])
    hi = des_point(True, 200.0)
    t = hi['series']['time_s']
    for i, ti in enumerate(t):
        if ti <= 0.9 + 1e-12:      # 0.9 本身不在窗口（开左端）
            hi['series']['vq_v'][i] = 1e6
    # 加入 duration 之后的样本（应被截掉）
    t.append(1.0001); hi['series']['vd_v'].append(1e6); hi['series']['vq_v'].append(1e6); hi['series']['speed_rpm'].append(1.0)
    hi['series']['id_a'].append(0.0); hi['series']['iq_a'].append(0.0)
    fake.table = {(V, 0.0): hi, (Vr, 0.0): des_point(False)}
    r = score(des_task, {'vdc_v': V}, 'L3')
    assert r['des_vhat'] == pytest.approx(200.0, rel=1e-9)


@pytest.mark.parametrize('mutate', ['empty', 'nan', 'reverse_speed', 'zero_speed', 'no_series'])
def test_des_boundary_missing(mutate, des_task, fake):
    V = 230.0; Vr = V * (1 - des_task['public']['delta'])
    hi = des_point(True, 200.0); s = hi['series']
    if mutate == 'empty':
        for k in s:
            s[k] = []
    elif mutate == 'nan':
        s['vd_v'][-1] = float('nan')
    elif mutate == 'reverse_speed':
        s['speed_rpm'] = [-10.0] * len(s['speed_rpm'])
    elif mutate == 'zero_speed':
        s['speed_rpm'] = [0.0] * len(s['speed_rpm'])
    else:
        hi['series'] = None
    fake.table = {(V, 0.0): hi, (Vr, 0.0): des_point(False)}
    r = score(des_task, {'vdc_v': V}, 'L3')
    # §3.2 A6：两点判定通过 → passed=true、u=0、margin=0、binding=high、des_vhat 不输出、原因 boundary_estimate_missing
    assert r['passed'] is True and r['u_min'] == 0.0 and r['margin'] == 0.0 and r['binding'] == 'high'
    assert r['des_vhat'] is None and r['des_sign_conflict'] is None and r['failure_reasons'] == ['boundary_estimate_missing']   # B3
    rob = robust_score(des_task, {'vdc_v': V})
    assert rob['robust_passed'] is True and rob['allpass_passed'] is True and rob['u_mean'] == 0.0 and rob['robust_margin'] == 0.0
    assert rob['failure_reasons'] == ['boundary_estimate_missing']      # §4.1 B1：K=1 稳健原因 = 单角度原因
    # 两点判定不通过 + 边界估计失败 → u 无定义
    fake.table[(Vr, 0.0)] = des_point(True)
    r = score(des_task, {'vdc_v': V}, 'L3')
    assert not r['passed'] and r['u_min'] is None and r['margin'] == -1 and r['binding'] is None
    assert r['failure_reasons'] == ['boundary_estimate_missing', 'low_point_feasible']


# ---------------- 稳健聚合：并列规则、K 角都执行、θ0=0 与单角度一致 ----------------
def _r(u, passed=None, reasons=()):
    return dict(u_min=u, passed=(u is not None and u >= 0) if passed is None else passed,
                margin=-1.0 if u is None else math.tanh(u / 3), failure_reasons=list(reasons), l3_calls=1)


def test_tie_rule():
    a = aggregate('F-TUN', 3.0, [0, 1, 2], [_r(0.0), _r(0.0), _r(0.0)])
    assert a['u_mean'] == 0 and a['robust_passed'] and a['failure_reasons'] == []
    a = aggregate('F-TUN', 3.0, [0, 1, 2], [_r(0.25), _r(-0.25, reasons=['threshold:overshoot_percent']), _r(0.0)])
    assert a['u_mean'] == 0 and not a['robust_passed']
    assert a['failure_reasons'] == ['angle_inconsistent', 'threshold:overshoot_percent']      # A5：u_mean=0 不加
    a = aggregate('F-DES', 3.0, [0], [_r(0.0, passed=False, reasons=['high_point_infeasible'])])
    assert not a['robust_passed'] and a['robust_margin'] == 0.0 and a['failure_reasons'] == ['high_point_infeasible']
    a = aggregate('F-DES', 3.0, [0], [_r(-2.0, reasons=['low_point_feasible'])])
    assert not a['robust_passed'] and a['failure_reasons'] == ['low_point_feasible']            # A5：K=1 不加
    a = aggregate('F-TUN', 3.0, [0, 1, 2], [_r(-1.0, reasons=['x']), _r(-1.0, reasons=['x']), _r(-1.0, reasons=['x'])])
    assert a['failure_reasons'] == ['mean_margin_negative', 'x']
    a = aggregate('F-DES', 3.0, [0], [_r(0.0, passed=True)])
    assert a['robust_passed'] and a['robust_margin'] == 0.0


def test_mean_is_of_u_not_margin():
    a = aggregate('F-TUN', 3.0, [0, 1, 2], [_r(9.0), _r(-2.0, reasons=['x']), _r(-2.0, reasons=['x'])])
    assert a['u_mean'] == pytest.approx(5 / 3) and a['robust_passed']
    assert sum(math.tanh(u / 3) for u in (9, -2, -2)) < 0       # 若对 margin 平均会判失败
    assert a['failure_reasons'] == ['angle_inconsistent']


def test_all_angles_executed_after_physical_failure(tun_task, fake):
    angles = tun_task['public']['robust_acceptance']['initial_mechanical_angles_rad']
    fake.table = {angles[0]: dict(status='physical_failure'), angles[1]: tun_metrics(), angles[2]: dict(status='infra_failure')}
    r = robust_score(tun_task, GOOD['F-TUN'])
    assert r['l3_calls'] == 3 and len(fake.calls) == 3 and r['u_mean'] is None and r['robust_margin'] == -1
    assert r['failure_reasons'] == ['angle_inconsistent', 'infra_failure', 'physical_failure']
    assert ROBUST_FIELDS <= set(r)


def test_env_reject_first_angle_still_runs_all(tun_task, fake):
    fake.default = dict(status='rejected_input')
    r = robust_score(tun_task, GOOD['F-TUN'])
    assert len(fake.calls) == 3 and r['l3_calls'] == 0 and r['failure_reasons'] == ['env_rejected_input']


def test_single_equals_theta0(tun_task, des_task, fake):
    angles = tun_task['public']['robust_acceptance']['initial_mechanical_angles_rad']
    fake.table = {angles[0]: tun_metrics(3.7), angles[1]: tun_metrics(3.9), angles[2]: tun_metrics(3.5)}
    rob = robust_score(tun_task, GOOD['F-TUN'])
    s = score(tun_task, GOOD['F-TUN'], 'L3', 0.0)
    strip = lambda x: {k: v for k, v in x.items() if k != 'evaluations'}
    assert strip(rob['single']) == strip(s) and rob['per_angle'][0] is rob['single']
    fake.table = {}; fake.default = des_point(True)
    rob = robust_score(des_task, GOOD['F-DES'])
    assert strip(rob['single']) == strip(score(des_task, GOOD['F-DES'], 'L3', 0.0))


def test_cost_deterministic(tun_task, des_task, est_task, fake):
    for default, n in [(tun_metrics(), 3), (dict(status='physical_failure'), 3), (dict(status='infra_failure'), 3)]:
        fake.default = default; fake.table = {}
        assert robust_score(tun_task, GOOD['F-TUN'])['l3_calls'] == n
        assert shift_score(tun_task, GOOD['F-TUN'])['l3_calls'] == n
    for default in (des_point(True), dict(status='physical_failure')):
        fake.default = default
        assert robust_score(des_task, GOOD['F-DES'])['l3_calls'] == 2
        assert score(des_task, GOOD['F-DES'], 'L1')['l3_calls'] == 0      # L1 不计 L3
    n0 = len(fake.calls)
    r = robust_score(est_task, {'parameters': dict(est_task['hidden']['plant'])})
    assert r['l3_calls'] == 0 and len(fake.calls) == n0


# ---------------- F-EST ----------------
def test_est_margin(est_task, fake):
    truth = est_task['hidden']['plant']; tol = est_task['public']['relative_tolerance']
    r = score(est_task, {'parameters': dict(truth)}, 'L1')
    assert r['passed'] and r['u_min'] == 1.0 and r['margin'] == pytest.approx(math.tanh(2.0)) and r['l3_calls'] == 0
    sub = {k: v * (1 + tol / 2) for k, v in truth.items()}; sub['lq_h'] = truth['lq_h'] * (1 - tol * 0.8)
    r = score(est_task, {'parameters': sub}, 'L3', 0.05)
    assert r['passed'] and r['binding'] == 'lq_h' and r['u_min'] == pytest.approx(0.2)
    sub['psi_f_wb'] = truth['psi_f_wb'] * (1 + 1.5 * tol)
    r = score(est_task, {'parameters': sub}, 'L2')
    assert not r['passed'] and r['failure_reasons'] == ['tolerance:psi_f_wb'] and r['u_min'] == pytest.approx(-0.5)
    rob = robust_score(est_task, {'parameters': sub})
    assert rob['robust_passed'] is False and rob['robust_margin'] == r['margin'] and rob['u_mean'] == r['u_min']
    assert rob['failure_reasons'] == ['tolerance:psi_f_wb'] and fake.calls == []
    assert rob['per_angle'] == [] and rob['angles'] == [] and rob['single']['u_min'] == r['u_min']      # B2


def test_est_monotone(est_task, fake):
    truth = est_task['hidden']['plant']; prev = None
    for i in range(41):
        e = -0.2 + 0.01 * i
        r = score(est_task, {'parameters': {**truth, 'rs_ohm': truth['rs_ohm'] * (1 + e)}}, 'L1')
        key = -abs(e)
        if prev is not None and key < prev[0]:
            assert r['margin'] < prev[1]
        prev = (key, r['margin'])
        assert r['passed'] == (abs(e) <= 0.10 + 1e-12) or abs(abs(e) - 0.10) < 1e-9


# ---------------- §5 偏移切片 ----------------
def test_shift_ratios_and_plant(tun_task, fake):
    fake.default = tun_metrics()
    ratios = G.shift_ratios()
    assert ratios == pytest.approx({'psi_f_wb': .28193 / .29252, 'ld_h': 2.025 / 2.814, 'lq_h': 2.605 / 2.793})
    assert [round(ratios[k], 5) for k in ('psi_f_wb', 'ld_h', 'lq_h')] == [0.9638, 0.71962, 0.93269]
    r = shift_score(tun_task, GOOD['F-TUN'])
    assert r['l3_calls'] == 3 and r['shift_ratios'] == ratios
    for c in fake.calls:
        for k, v in PLANT.items():
            assert c['plant'][k] == pytest.approx(v * ratios.get(k, 1.0), rel=1e-15)
        assert c['level'] == 'L3'
    assert tun_task['hidden']['plant'] == PLANT           # 不改题目
    tun_task['hidden']['plant'].pop('ld_h')              # 缺省键取 bench 标称（A16，由 runtime.shifted_plant 处理）
    fake.calls.clear(); shift_score(tun_task, GOOD['F-TUN'], {'ld_h': 0.5})
    from pmsm_env.params import load_params
    # §11.3：缺键取 load_params()[0]（= 仿真缺省），不是 common.NOMINAL 的四舍五入值（两者差 ~1e-8 H）
    assert fake.calls[0]['plant']['ld_h'] == load_params()[0].ld_h * 0.5


def test_shift_not_for_est(est_task):
    with pytest.raises(ValueError):
        shift_score(est_task, {'parameters': dict(est_task['hidden']['plant'])})


# ---------------- §4.2 训练角轮换 ----------------
@pytest.mark.parametrize('identity', ['0|ref|0', '17|trusted://r2v6/abc|3', 'x', '训练|样本'])
def test_training_angle(identity):
    A = G.family_angles('F-TUN')
    h = int.from_bytes(hashlib.sha256(('r2m1-v6|angle|' + identity).encode()).digest()[:8], 'big')
    assert training_angle(identity, A) == A[h % 3] == G.training_angle(identity, 'F-TUN')
    assert training_angle(identity, G.family_angles('F-DES')) == 0.0 == G.training_angle(identity, 'F-DES')


def test_angle_sets_match_spec():
    # 规格 §1.3 写的十进制值是 π/36、π/18；生成器写入的是 (1/3)·(π/12)、(2/3)·(π/12)，差 1–2 ulp（歧义 A12）
    assert G.family_angles('F-TUN') == pytest.approx([0.0, 0.08726646259971647, 0.17453292519943295], abs=1e-15)
    assert G.family_angles('F-TUN')[1:] == [(1 / 3) * (math.pi / 12), (2 / 3) * (math.pi / 12)]
    assert G.family_angles('F-DES') == [0.0] and G.family_angles('F-EST') == []
    assert G.angle_set(6) == pytest.approx([f * math.pi / 12 for f in (0, 1 / 3, 2 / 3, 1 / 6, 1 / 2, 5 / 6)])
