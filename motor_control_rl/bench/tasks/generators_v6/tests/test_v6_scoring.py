"""v6 参考判分：输入解析、裕量公式与符号、失败原因、稳健合成、成本口径。
解析与公式用桩仿真（不运行 L3）；真实仿真用例需 R2_RUNTIME_DIR（见 conftest）。"""
import json
from pathlib import Path
import math

import pytest

from tasks.generators_v6 import common as C, scoring as S, tuning, design
from conftest import needs_sim

TUN_PUBLIC = tuning.public_fields(3, dict(C.NOMINAL), dict(target_speed_rpm=700.0, vdc_v=400), 0.06)
DES_PUBLIC = design.public_fields(2, dict(C.NOMINAL), dict(target_speed_rpm=800.0, duration_s=1.0, load_torque_nm=15.0))
EST_PUBLIC = {'version': C.VERSION, 'family': 'F-EST', 'relative_tolerance': 0.1, 'margin': {'scale_c': 0.5},
              'parameter_bounds': {'rs_ohm': [0.05, 0.3], 'inertia_kgm2': [0.004, 0.025]}}
for p in (TUN_PUBLIC, DES_PUBLIC):
    p['version'] = C.VERSION


def fake_task(public, plant=None):
    return {'public': public, 'hidden': {'plant': plant or {'rs_ohm': 0.1, 'inertia_kgm2': 0.01},
                                         'scenarios': [dict(target_speed_rpm=700.0, duration_s=0.8)],
                                         'public_sha256': C.public_digest(public)}}


@pytest.mark.parametrize('bad', [
    '{"gains":{"kp_d_v_per_a":1,"kp_d_v_per_a":2}}', '{"gains":{"kp_d_v_per_a":NaN}}', '{"gains":{"kp_d_v_per_a":Infinity}}',
    '{"gains":{"kp_d_v_per_a":true}}', '{"gains":{"kp_d_v_per_a":"1"}}', '{"gains":{"kp_d_v_per_a":null}}',
    '{"gains":{"kp_d_v_per_a":[1]}}', '{"gains":{}}', '{"gains":{"kp_d_v_per_a":1},"x":1}', '{"gains":{"nope":1}}',
    '{"gains":{"kp_d_v_per_a":301}}', '{"gains":{"kp_d_v_per_a":-0.1}}', '[]', 'not json', '{"vdc_v":100}'])
def test_tun_rejects(bad, monkeypatch):
    monkeypatch.setattr(S.R, 'evaluate', lambda *a, **k: pytest.fail('非法输入不得仿真'))
    r = S.score(fake_task(TUN_PUBLIC), bad, 'L1')
    assert r['passed'] is False and r['margin'] == -1.0 and r['failure_reasons'] == ['rejected_input'] and r['l3_calls'] == 0


@pytest.mark.parametrize('bad', [{'parameters': {'rs_ohm': 0.1}}, {'parameters': {'rs_ohm': 0.1, 'inertia_kgm2': 0.01, 'ld_h': 0.003}},
                                 {'parameters': {'rs_ohm': 0.01, 'inertia_kgm2': 0.01}}])
def test_est_field_set_and_bounds(bad):
    r = S.score(fake_task(EST_PUBLIC), bad, 'L1')
    assert r['status'] == 'rejected_input' and r['margin'] == -1.0


def test_est_margin_formula_and_level_independence():
    t = fake_task(EST_PUBLIC, {'rs_ohm': 0.1, 'inertia_kgm2': 0.01})
    sub = {'parameters': {'rs_ohm': 0.105, 'inertia_kgm2': 0.0092}}     # 误差 5%、8%
    a, b = S.score(t, sub, 'L1'), S.score(t, sub, 'L3')
    u = (0.1 - 0.08) / 0.1
    assert a['passed'] and a['u_min'] == pytest.approx(u) and a['binding'] == 'inertia_kgm2'
    assert a['margin'] == pytest.approx(math.tanh(u / 0.5))
    assert (a['passed'], a['margin']) == (b['passed'], b['margin']) and a['l3_calls'] == b['l3_calls'] == 0
    bad = S.score(t, {'parameters': {'rs_ohm': 0.1, 'inertia_kgm2': 0.0115}}, 'L3')
    assert not bad['passed'] and bad['u_min'] == pytest.approx(-0.5) and bad['failure_reasons'] == ['tolerance:inertia_kgm2']


def _stub(metrics, status='ok'):
    def ev(plant, scenario, sub, level, theta0=0.0, trace=False):
        return dict(status=status, metrics=dict(metrics), cpu_s=0.01, l3_call=level == 'L3', theta0_rad=theta0)
    return ev


GOOD = dict(overshoot_percent=3.60, settling_time_s=0.40, steady_state_error_rpm=-0.5, peak_sampled_current_vector_a=10.0,
            voltage_saturation_fraction=0.0)


def test_tun_margin_is_min_over_metrics(monkeypatch):
    monkeypatch.setattr(S.R, 'evaluate', _stub(GOOD))
    r = S.score(fake_task(TUN_PUBLIC), {'gains': {'kp_d_v_per_a': 3.0}}, 'L3')
    g = C.TUN_GUARD
    exp = min((3.84 - 3.60) / g['overshoot_percent'], (0.54 - 0.40) / g['settling_time_s'], (7.0 - 0.5) / g['steady_state_error_rpm'],
              (25 - 10) / g['peak_sampled_current_vector_a'], 0.10 / g['voltage_saturation_fraction'])
    assert r['passed'] and r['u_min'] == pytest.approx(exp) and r['binding'] == 'overshoot_percent'
    assert r['margin'] == pytest.approx(math.tanh(exp / C.MARGIN_C)) and r['l3_calls'] == 1


def test_tun_threshold_inclusive_and_sign(monkeypatch):
    monkeypatch.setattr(S.R, 'evaluate', _stub({**GOOD, 'overshoot_percent': 3.84}))
    r = S.score(fake_task(TUN_PUBLIC), {'gains': {'kp_d_v_per_a': 3.0}}, 'L3')
    assert r['passed'] and r['u_min'] == 0 and r['margin'] == 0
    monkeypatch.setattr(S.R, 'evaluate', _stub({**GOOD, 'overshoot_percent': 3.90}))
    r = S.score(fake_task(TUN_PUBLIC), {'gains': {'kp_d_v_per_a': 3.0}}, 'L3')
    assert not r['passed'] and r['margin'] < 0 and r['failure_reasons'] == ['threshold:overshoot_percent']


@pytest.mark.parametrize('status,reason', [('physical_failure', 'physical_failure'), ('infra_failure', 'infra_failure')])
def test_tun_status_failure_is_lower_bound(status, reason, monkeypatch):
    monkeypatch.setattr(S.R, 'evaluate', _stub({}, status))
    r = S.score(fake_task(TUN_PUBLIC), {'gains': {'kp_d_v_per_a': 3.0}}, 'L3')
    assert not r['passed'] and r['margin'] == -1.0 and r['failure_reasons'] == [reason]


def test_v14_settling_not_reached_is_finite_negative(monkeypatch):
    """V14：status=ok 且 settling_time_s 为 null → 按上界 duration_s=0.8 s 计，u=(0.54−0.8)/0.015，原因 settling_not_reached；其余阈值失败照列。"""
    monkeypatch.setattr(S.R, 'evaluate', _stub({**GOOD, 'settling_time_s': None, 'overshoot_percent': 3.90}))
    r = S.score(fake_task(TUN_PUBLIC), {'gains': {'kp_d_v_per_a': 3.0}}, 'L3')
    u = (0.54 - 0.8) / 0.015
    assert not r['passed'] and r['u_min'] == pytest.approx(u) and r['binding'] == 'settling_time_s'
    assert r['margin'] == pytest.approx(math.tanh(u / 3)) and r['margin'] > -1
    assert r['failure_reasons'] == ['settling_not_reached', 'threshold:overshoot_percent']


def test_other_missing_metric_is_lower_bound_and_lists_all(monkeypatch):
    """其他指标缺失（这里超调为 null）仍是 metric_missing、u 无定义、margin −1；其余阈值失败照列。"""
    monkeypatch.setattr(S.R, 'evaluate', _stub({**GOOD, 'overshoot_percent': None, 'settling_time_s': 0.60}))
    r = S.score(fake_task(TUN_PUBLIC), {'gains': {'kp_d_v_per_a': 3.0}}, 'L1')
    assert r['margin'] == -1.0 and r['u_min'] is None
    assert r['failure_reasons'] == ['metric_missing:overshoot_percent', 'threshold:settling_time_s']


def test_binding_tie_uses_table_order(monkeypatch):
    """A13：超调与调节时间的 u 恰好并列（二进制精确值）时，binding 取 §3.1 表中靠前的超调。"""
    pub = json.loads(json.dumps(TUN_PUBLIC))
    pub['limits'].update(overshoot_percent=4.0, settling_time_s=0.5)
    pub['margin']['guard'].update(overshoot_percent=0.25, settling_time_s=0.25)
    monkeypatch.setattr(S.R, 'evaluate', _stub({**GOOD, 'overshoot_percent': 3.75, 'settling_time_s': 0.25}))
    r = S.score(fake_task(pub), {'gains': {'kp_d_v_per_a': 3.0}}, 'L3')
    assert r['u_min'] == 1.0 and r['binding'] == 'overshoot_percent'


def _des_stub(points, speed=800.0, v_mod=100.0):
    """points：V、V_reduced 两点各一个 (status, sse_rpm, peak_a)。V 点附带末段轨迹（V̂ = √3/0.94·v_mod）。"""
    it = iter(points)

    def ev(plant, scenario, sub, level, theta0=0.0, trace=False):
        st, e, i = next(it)
        r = dict(status=st, metrics=None if st != 'ok' else dict(steady_state_error_rpm=e, peak_sampled_current_vector_a=i),
                 cpu_s=0.0, l3_call=(level == 'L3' and st != 'rejected_input'), theta0_rad=theta0)
        if trace and st == 'ok':
            t = [k * 1e-4 for k in range(1, 10001)]
            r['series'] = dict(time_s=t, vd_v=[0.0] * len(t), vq_v=[v_mod] * len(t), speed_rpm=[speed] * len(t))
        return r
    return ev


def test_des_a4_env_rejected_high_and_feasible_low(monkeypatch):
    monkeypatch.setattr(S.R, 'evaluate', _des_stub([('rejected_input', None, None), ('ok', 0.1, 10.0)]))
    r = S.score(fake_task(DES_PUBLIC), {'vdc_v': 200.0}, 'L3')
    assert not r['passed'] and r['margin'] == -1.0 and r['u_min'] is None
    assert r['failure_reasons'] == ['env_rejected_input@V', 'low_point_feasible'] and r['l3_calls'] == 1


def test_des_a6_pass_but_boundary_estimate_missing(monkeypatch):
    """两点判定通过、末段平均转速与目标反号使 V̂ 不可算：passed 不变，u=0、margin=0，原因 boundary_estimate_missing；K=1 三口径一致。"""
    monkeypatch.setattr(S.R, 'evaluate', _des_stub([('ok', 0.1, 10.0), ('ok', 50.0, 10.0)], speed=-5.0))
    r = S.score(fake_task(DES_PUBLIC), {'vdc_v': 200.0}, 'L3')
    assert r['passed'] and r['u_min'] == 0.0 and r['margin'] == 0.0 and r['failure_reasons'] == ['boundary_estimate_missing']
    monkeypatch.setattr(S.R, 'evaluate', _des_stub([('ok', 0.1, 10.0), ('ok', 50.0, 10.0)], speed=-5.0))
    rr = S.robust_score(fake_task(DES_PUBLIC), {'vdc_v': 200.0})
    assert rr['robust_passed'] and rr['allpass_passed'] and rr['robust_margin'] == 0.0
    assert rr['failure_reasons'] == ['boundary_estimate_missing']                    # B1
    assert r['des_vhat'] is None and r['des_sign_conflict'] is None                  # B3


@pytest.mark.parametrize('pub', ['tun', 'des'])
@pytest.mark.parametrize('damage', ['missing', 'empty', 'nan'])
def test_robust_missing_acceptance_is_infra(pub, damage, monkeypatch):
    """§1.2.7 / §4.2：题面缺 robust_acceptance 或角度列表非法 → infra_failure，不仿真。"""
    monkeypatch.setattr(S.R, 'evaluate', lambda *a, **k: pytest.fail('不得仿真'))
    p = json.loads(json.dumps(TUN_PUBLIC if pub == 'tun' else DES_PUBLIC))
    t = fake_task(p)          # 先算摘要，再损坏题面（NaN 无法序列化）
    if damage == 'missing':
        del p['robust_acceptance']
    else:
        p['robust_acceptance']['initial_mechanical_angles_rad'] = [] if damage == 'empty' else [float('nan')]
    sub = {'gains': {'kp_d_v_per_a': 3.0}} if pub == 'tun' else {'vdc_v': 200.0}
    for fn in (S.robust_score, S.shift_score):
        rr = fn(t, sub)
        assert rr['failure_reasons'] == ['infra_failure'] and rr['l3_calls'] == 0 and rr['per_angle'] == [] and rr['angles'] == []
        assert not rr['robust_passed'] and not rr['allpass_passed'] and rr['robust_margin'] == -1.0 and rr['u_mean'] is None
        assert rr['single']['status'] == 'infra_failure' and rr['single']['u_min'] is None


def test_robust_corruption_runs_all_angles(monkeypatch):
    """B4：单角度判分发现任务损坏 → K 个角度都走、各记 infra_failure、0 次 L3。"""
    monkeypatch.setattr(S.R, 'evaluate', lambda *a, **k: pytest.fail('不得仿真'))
    t = fake_task(TUN_PUBLIC); del t['hidden']['scenarios']
    rr = S.robust_score(t, {'gains': {'kp_d_v_per_a': 3.0}})
    assert len(rr['per_angle']) == 3 and all(x['status'] == 'infra_failure' for x in rr['per_angle'])
    assert rr['failure_reasons'] == ['infra_failure'] and rr['l3_calls'] == 0 and not rr['robust_passed']


def test_est_robust_per_angle_empty():
    t = fake_task(EST_PUBLIC, {'rs_ohm': 0.1, 'inertia_kgm2': 0.01})
    rr = S.robust_score(t, {'parameters': {'rs_ohm': 0.105, 'inertia_kgm2': 0.0092}})
    assert rr['per_angle'] == [] and rr['angles'] == [] and rr['robust_passed'] and rr['single']['passed']


def test_des_keys_null_without_estimate(monkeypatch):
    """B3：低点 <10 V、非法输入时 F-DES 仍输出 des_vhat/des_sign_conflict，值为 null；其他族不输出。"""
    monkeypatch.setattr(S.R, 'evaluate', lambda *a, **k: pytest.fail('不得仿真'))
    for sub in ({'vdc_v': 10.5}, {'vdc_v': 'x'}):
        r = S.score(fake_task(DES_PUBLIC), sub, 'L3')
        assert r['des_vhat'] is None and r['des_sign_conflict'] is None
    r = S.score(fake_task(TUN_PUBLIC), {'gains': {'kp_d_v_per_a': -1}}, 'L3')
    assert 'des_vhat' not in r and 'des_sign_conflict' not in r


def test_des_margin_from_vhat(monkeypatch):
    """V̂ = √3/0.94·100 = 184.27 V；V=200、δ=0.1 → u_hi=8.536、u_lo=2.317 → u=2.317（低点绑定）。"""
    monkeypatch.setattr(S.R, 'evaluate', _des_stub([('ok', 0.1, 10.0), ('ok', 50.0, 10.0)]))
    r = S.score(fake_task(DES_PUBLIC), {'vdc_v': 200.0}, 'L3')
    vhat = math.sqrt(3) / 0.94 * 100
    assert r['des_vhat'] == pytest.approx(vhat) and r['binding'] == 'low'
    assert r['u_min'] == pytest.approx((1 - 180 / vhat) / 0.01) and r['passed']


def test_shifted_plant_fills_missing_from_nominal():
    from tasks.generators_v6 import runtime as R
    from pmsm_env.params import load_params
    out = R.shifted_plant({'rs_ohm': 0.1}, {'psi_f_wb': 0.5})
    assert out == {'rs_ohm': 0.1, 'psi_f_wb': load_params()[0].psi_f_wb * 0.5}
    with pytest.raises(KeyError):
        R.shifted_plant({}, {'nope': 1.0})


@pytest.mark.parametrize('bad', [10**400, True])
def test_huge_int_and_bool_rejected(bad):
    r = S.score(fake_task(TUN_PUBLIC), {'gains': {'kp_d_v_per_a': bad}}, 'L1')
    assert r['status'] == 'rejected_input'


@pytest.mark.parametrize('th', [True, float('nan'), float('inf'), '0.1'])
def test_bad_theta0_rejected(th):
    r = S.score(fake_task(TUN_PUBLIC), {'gains': {'kp_d_v_per_a': 3.0}}, 'L3', theta0=th)
    assert r['status'] == 'rejected_input' and r['l3_calls'] == 0


def test_corrupted_task_is_infra(monkeypatch):
    t = fake_task(TUN_PUBLIC); del t['hidden']['scenarios']
    r = S.score(t, {'gains': {'kp_d_v_per_a': 3.0}}, 'L3')
    assert r['status'] == 'infra_failure' and r['failure_reasons'] == ['infra_failure'] and r['margin'] == -1.0


def test_evaluate_exception_costs_zero(monkeypatch):
    """A10：evaluate 抛异常 → infra_failure，不计 L3。"""
    def boom(*a, **k):
        raise RuntimeError('x')
    monkeypatch.setattr(S.R, 'evaluate', boom)
    r = S.score(fake_task(TUN_PUBLIC), {'gains': {'kp_d_v_per_a': 3.0}}, 'L3')
    assert r['failure_reasons'] == ['infra_failure'] and r['l3_calls'] == 0


def test_theta0_only_for_l3():
    r = S.score(fake_task(TUN_PUBLIC), {'gains': {'kp_d_v_per_a': 3.0}}, 'L1', theta0=0.1)
    assert r['status'] == 'rejected_input'


def test_des_low_voltage_zero_calls(monkeypatch):
    monkeypatch.setattr(S.R, 'evaluate', lambda *a, **k: pytest.fail('低点<10 V 不得仿真'))
    r = S.score(fake_task(DES_PUBLIC), {'vdc_v': 10.5}, 'L3')
    assert not r['passed'] and r['margin'] == -1.0 and r['failure_reasons'] == ['lower_voltage_below_10V'] and r['l3_calls'] == 0


def _seq_stub(monkeypatch, per_angle):
    """per_angle: 每个角度一个 dict（覆盖 GOOD 中的指标）或字符串状态（如 'physical_failure'）。"""
    it = iter(per_angle)

    def ev(plant, scenario, sub, level, theta0=0.0, trace=False):
        x = next(it)
        if isinstance(x, str):
            return dict(status=x, metrics=None, cpu_s=0.0, l3_call=True, theta0_rad=theta0)
        return dict(status='ok', metrics={**GOOD, **x}, cpu_s=0.0, l3_call=True, theta0_rad=theta0)
    monkeypatch.setattr(S.R, 'evaluate', ev)


SUB = {'gains': {'kp_d_v_per_a': 3.0}}


def test_spec_example_A_mean_passes_allpass_fails(monkeypatch):
    """规格 §4.3 算例 A：超调 3.76/3.80/3.86（阈值 3.84）→ u 0.4/0.2/−0.1，ū=0.16667 ≥ 0。"""
    _seq_stub(monkeypatch, [{'overshoot_percent': 3.76}, {'overshoot_percent': 3.80}, {'overshoot_percent': 3.86}])
    rr = S.robust_score(fake_task(TUN_PUBLIC), SUB)
    assert rr['angles'] == C.angle_set(3) and rr['l3_calls'] == 3
    assert rr['u_mean'] == pytest.approx(0.1666667, abs=1e-6) and rr['robust_passed']
    assert rr['robust_margin'] == pytest.approx(0.0554985, abs=1e-6)
    assert not rr['allpass_passed'] and rr['allpass_margin'] == pytest.approx(-0.0333210, abs=1e-6)
    assert rr['single']['passed'] and rr['failure_reasons'] == ['angle_inconsistent']


def test_spec_example_B_mean_fails(monkeypatch):
    """算例 B（反例）：3.80/3.86/3.89 → u 0.2/−0.1/−0.25，ū=−0.05 < 0；单角度（θ0=0）通过。"""
    _seq_stub(monkeypatch, [{'overshoot_percent': 3.80}, {'overshoot_percent': 3.86}, {'overshoot_percent': 3.89}])
    rr = S.robust_score(fake_task(TUN_PUBLIC), SUB)
    assert rr['u_mean'] == pytest.approx(-0.05, abs=1e-9) and not rr['robust_passed']
    assert rr['robust_margin'] == pytest.approx(-0.0166651, abs=1e-6)
    assert rr['single']['passed'] and not rr['allpass_passed']
    assert rr['failure_reasons'] == ['angle_inconsistent', 'mean_margin_negative', 'threshold:overshoot_percent']
    assert rr['angles'] == C.angle_set(3)


def test_spec_example_C_binding_metric_differs(monkeypatch):
    """算例 C：角 0 由调节时间绑定（0.53 s，u=0.6667），角 1、2 由超调绑定（u 0.7、0.95）；ū=0.77222。"""
    _seq_stub(monkeypatch, [{'overshoot_percent': 3.60, 'settling_time_s': 0.53}, {'overshoot_percent': 3.70},
                            {'overshoot_percent': 3.65}])
    rr = S.robust_score(fake_task(TUN_PUBLIC), SUB)
    assert rr['per_angle'][0]['binding'] == 'settling_time_s' and rr['per_angle'][0]['u_min'] == pytest.approx(0.666667, abs=1e-6)
    assert rr['u_mean'] == pytest.approx(0.772222, abs=1e-6) and rr['robust_margin'] == pytest.approx(0.251869, abs=1e-6)
    assert rr['robust_passed'] and rr['allpass_passed'] and rr['allpass_margin'] == pytest.approx(0.218635, abs=1e-6)
    assert rr['failure_reasons'] == []


def test_tie_rule_des_clamped_zero(monkeypatch):
    """平局规则：单角度判定失败但 u 截为 0（F-DES 符号冲突情形）→ 主口径不通过。用桩替换单角度判分。"""
    t = fake_task(DES_PUBLIC)
    monkeypatch.setattr(S, 'score', lambda *a, **k: dict(passed=False, margin=0.0, u_min=0.0, failure_reasons=['low_point_feasible'], l3_calls=2))
    rr = S.robust_score(t, {'vdc_v': 200})
    assert rr['u_mean'] == 0 and not rr['robust_passed'] and not rr['allpass_passed'] and rr['l3_calls'] == 2
    assert rr['failure_reasons'] == ['low_point_feasible']        # K=1：与单角度原因相同，不加 mean_margin_negative


@pytest.mark.parametrize('status', ['physical_failure', 'infra_failure'])
def test_spec_example_D_hard_failure_on_one_angle(status, monkeypatch):
    """算例 D：前两角大裕量，第三角物理失效/基础设施失败 → 主口径不通过、M=−1，仍计 3 次 L3。"""
    _seq_stub(monkeypatch, [{'overshoot_percent': 3.0}, {'overshoot_percent': 3.0}, status])
    rr = S.robust_score(fake_task(TUN_PUBLIC), SUB)
    assert not rr['robust_passed'] and rr['robust_margin'] == -1.0 and rr['u_mean'] is None
    assert not rr['allpass_passed'] and rr['allpass_margin'] == -1.0 and rr['l3_calls'] == 3
    assert rr['failure_reasons'] == sorted(['angle_inconsistent', status])


def test_robust_rejected_input_zero_calls(monkeypatch):
    monkeypatch.setattr(S.R, 'evaluate', lambda *a, **k: pytest.fail('非法输入不得仿真'))
    rr = S.robust_score(fake_task(TUN_PUBLIC), {'gains': {'kp_d_v_per_a': -1}})
    assert not rr['robust_passed'] and rr['robust_margin'] == -1.0 and rr['l3_calls'] == 0 and len(rr['per_angle']) == 1
    assert rr['angles'] == C.angle_set(3) and rr['failure_reasons'] == ['rejected_input']


def test_des_public_uses_single_angle():
    assert DES_PUBLIC['robust_acceptance']['initial_mechanical_angles_rad'] == [0.0]
    assert TUN_PUBLIC['robust_acceptance']['initial_mechanical_angles_rad'] == C.angle_set(3)
    assert TUN_PUBLIC['robust_acceptance']['aggregation'] == 'mean_margin'


def test_shift_not_applicable_to_est():
    with pytest.raises(ValueError):
        S.shift_score(fake_task(EST_PUBLIC), {'parameters': {'rs_ohm': 0.1, 'inertia_kgm2': 0.01}})


# ---------------- 真实仿真 ----------------
@needs_sim
def test_angle_runner_theta0_zero_matches_frozen_evaluate():
    import fidelity
    from tasks.generators_v6 import runtime as R
    from tasks.generators_v6.baselines import classical
    t = tuning.generate(10**9 + 5, 3, mode='legacy', guard_units='off')
    p, h = t['public'], t['hidden']
    sub = {'gains': {**p['default_gains'], **classical(p)['gains']}}
    with R._Redirect():
        a = fidelity.evaluate(h['plant'], h['scenarios'][0], sub, 'L3')
        b = R._angle_l3(h['plant'], h['scenarios'][0], sub, 0.0, False)
    keys = [k for k in a['metrics'] if k not in ('window',)]
    assert all(a['metrics'][k] == b['metrics'][k] for k in keys)
    c = R.evaluate(h['plant'], h['scenarios'][0], sub, 'L3', theta0=C.family_angles('F-TUN')[1])
    assert c['status'] == 'ok' and c['l3_call'] and c['metrics']['overshoot_percent'] != a['metrics']['overshoot_percent']


@needs_sim
def test_des_boundary_estimate_brackets_two_point_judgement():
    from tasks.generators_v6.baselines import classical
    t = design.generate(10**9 + 7, 2, guard_units='off')
    v = classical(t['public'])['vdc_v']
    r = S.score(t, {'vdc_v': v}, 'L3')
    assert r['l3_calls'] == 2 and r['des_vhat'] > 0
    if r['passed']:
        assert r['margin'] >= 0
    else:
        assert r['margin'] <= 0


# ---------------- 第 3.2 版：红队 M1、L2、完整性、空键 ----------------
ADV = Path(__file__).resolve().parents[3] / 'adversarial/R2_v6'


@pytest.mark.parametrize('name,fam', [('tun_bytes_utf8', 'tun'), ('tun_bytes_utf8_bom', 'tun'), ('tun_bytes_utf16', 'tun'), ('des_bytes', 'des')])
def test_m1_bytes_rejected(name, fam, monkeypatch):
    """M1：红队 4 个 bytes 对抗样本（内容是合法 JSON）一律 rejected_input，0 次 L3。"""
    import base64
    monkeypatch.setattr(S.R, 'evaluate', lambda *a, **k: pytest.fail('bytes 不得仿真'))
    adv = json.loads((ADV / f'R2v6-adv-{name}.json').read_text())
    raw = base64.b64decode(adv['submission']['bytes_b64'])
    pub = TUN_PUBLIC if fam == 'tun' else DES_PUBLIC
    for b in (raw, bytearray(raw)):
        r = S.score(fake_task(pub), b, 'L1')
        assert r['status'] == 'rejected_input' and r['failure_reasons'] == ['rejected_input'] and r['l3_calls'] == 0


@pytest.mark.parametrize('what', ['limit', 'guard', 'angles', 'missing'])
def test_public_tamper_is_infra(what, monkeypatch):
    """§8.7：题面被改或缺 public_sha256 → infra_failure，不仿真。"""
    monkeypatch.setattr(S.R, 'evaluate', lambda *a, **k: pytest.fail('不得仿真'))
    t = fake_task(json.loads(json.dumps(TUN_PUBLIC)))
    if what == 'limit':
        t['public']['limits']['overshoot_percent'] = 50
    elif what == 'guard':
        t['public']['margin']['guard']['overshoot_percent'] = 99.0
    elif what == 'angles':
        t['public']['robust_acceptance']['initial_mechanical_angles_rad'] = [0.0]
    else:
        del t['hidden']['public_sha256']
    r = S.score(t, {'gains': {'kp_d_v_per_a': 3.0}}, 'L3')
    assert r['status'] == 'infra_failure' and r['failure_reasons'] == ['infra_failure'] and r['l3_calls'] == 0
    rr = S.robust_score(t, {'gains': {'kp_d_v_per_a': 3.0}})
    assert not rr['robust_passed'] and rr['failure_reasons'] == ['infra_failure'] and rr['l3_calls'] == 0


def test_l2_metrics_are_python_float():
    import numpy as np
    from tasks.generators_v6 import runtime as R
    r = R._floats(dict(metrics=dict(a=np.float64(1.5), b=np.int64(2), c=None, d=3, e=True, f=np.float32(0.25))))
    m = r['metrics']
    assert type(m['a']) is float and type(m['b']) is float and m['c'] is None and type(m['d']) is float and m['e'] is True
    assert type(m['f']) is float and m['f'] == 0.25


def test_des_single_null_keys_when_angles_unknown(monkeypatch):
    monkeypatch.setattr(S.R, 'evaluate', lambda *a, **k: pytest.fail('不得仿真'))
    p = json.loads(json.dumps(DES_PUBLIC)); del p['robust_acceptance']
    rr = S.robust_score(fake_task(p), {'vdc_v': 200.0})
    assert rr['single']['des_vhat'] is None and rr['single']['des_sign_conflict'] is None
    p2 = json.loads(json.dumps(TUN_PUBLIC)); del p2['robust_acceptance']
    assert 'des_vhat' not in S.robust_score(fake_task(p2), {'gains': {'kp_d_v_per_a': 3.0}})['single']


# ---------------- 第 4 版 V18：graded 与只判不计 ----------------
def _window_pub(**limits):
    p = json.loads(json.dumps(TUN_PUBLIC))
    p['limits'].update(limits); p['margin']['graded'] = ['overshoot_percent', 'settling_time_s', 'peak_sampled_current_vector_a']
    return p


def test_v18_check_only_metric_does_not_cap_u(monkeypatch):
    """饱和比例恒为 0 时，旧口径 u 被 limit/0.005 封顶（这里 0.06/0.005 = 12）；graded 口径不封顶。"""
    monkeypatch.setattr(S.R, 'evaluate', _stub({**GOOD, 'overshoot_percent': 0.0, 'settling_time_s': 0.1, 'peak_sampled_current_vector_a': 1.0}))
    legacy = json.loads(json.dumps(TUN_PUBLIC)); legacy['limits']['voltage_saturation_fraction'] = 0.06
    r_old = S.score(fake_task(legacy), {'gains': {'kp_d_v_per_a': 3.0}}, 'L3')
    r_new = S.score(fake_task(_window_pub(voltage_saturation_fraction=0.06)), {'gains': {'kp_d_v_per_a': 3.0}}, 'L3')
    assert r_old['u_min'] == pytest.approx(12.0) and r_old['binding'] == 'voltage_saturation_fraction'
    assert r_new['u_min'] == pytest.approx(3.84 / 0.2) and r_new['binding'] == 'overshoot_percent'


def test_v18_check_only_violation_counts(monkeypatch):
    monkeypatch.setattr(S.R, 'evaluate', _stub({**GOOD, 'steady_state_error_rpm': 8.0}))
    r = S.score(fake_task(_window_pub()), {'gains': {'kp_d_v_per_a': 3.0}}, 'L3')
    assert not r['passed'] and r['u_min'] == pytest.approx((7 - 8) / 0.05) and r['binding'] == 'steady_state_error_rpm'
    assert r['failure_reasons'] == ['threshold:steady_state_error_rpm']


def test_v18_bad_graded_is_infra(monkeypatch):
    monkeypatch.setattr(S.R, 'evaluate', _stub(GOOD))
    p = _window_pub(); p['margin']['graded'] = []
    assert S.score(fake_task(p), {'gains': {'kp_d_v_per_a': 3.0}}, 'L3')['status'] == 'infra_failure'


# ---------------- V28：规格写死的几处 ----------------
@pytest.mark.parametrize('bad', [[], 'overshoot_percent', ('overshoot_percent',), {'overshoot_percent': 1}, ['overshoot_percent', 'overshoot_percent'],
                                 ['overshoot_percent', 1], ['nope'], None])
def test_v28_graded_must_be_json_list_checked_before_sim(bad, monkeypatch):
    monkeypatch.setattr(S.R, 'evaluate', lambda *a, **k: pytest.fail('graded 不合法时不得仿真'))
    p = _window_pub(); p['margin']['graded'] = bad
    r = S.score(fake_task(p), {'gains': {'kp_d_v_per_a': 3.0}}, 'L3')
    assert r['status'] == 'infra_failure' and r['l3_calls'] == 0 and r['u_min'] is None and not r['passed']
    rr = S.robust_score(fake_task(p), {'gains': {'kp_d_v_per_a': 3.0}})
    assert rr['l3_calls'] == 0 and not rr['robust_passed'] and 'infra_failure' in rr['failure_reasons']


def test_v28_digest_exact_lowercase_hex(monkeypatch):
    monkeypatch.setattr(S.R, 'evaluate', _stub(GOOD))
    p = _window_pub(); t = fake_task(p)
    assert S.score(t, {'gains': {'kp_d_v_per_a': 3.0}}, 'L3')['status'] != 'infra_failure'
    for bad in (t['hidden']['public_sha256'].upper(), ' ' + t['hidden']['public_sha256'], t['hidden']['public_sha256'] + '\n'):
        t2 = fake_task(p); t2['hidden']['public_sha256'] = bad
        monkeypatch.setattr(S.R, 'evaluate', lambda *a, **k: pytest.fail('摘要不符不得仿真'))
        r = S.score(t2, {'gains': {'kp_d_v_per_a': 3.0}}, 'L3')
        assert r['status'] == 'infra_failure' and r['l3_calls'] == 0
        monkeypatch.setattr(S.R, 'evaluate', _stub(GOOD))


def test_v28_scoring_ignores_tuning_mode(monkeypatch):
    monkeypatch.setattr(S.R, 'evaluate', _stub({**GOOD, 'steady_state_error_rpm': 8.0}))
    outs = []
    for mode in ('window', 'legacy', 'anything', None):
        p = _window_pub()
        if mode is None:
            p.pop('tuning_mode', None)
        else:
            p['tuning_mode'] = mode
        r = S.score(fake_task(p), {'gains': {'kp_d_v_per_a': 3.0}}, 'L3')
        outs.append((r['passed'], r['u_min'], r['binding'], r['failure_reasons']))
    assert all(o == outs[0] for o in outs)
