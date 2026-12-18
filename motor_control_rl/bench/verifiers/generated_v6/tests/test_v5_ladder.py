"""规格第 5 版（保真阶梯 v2）对齐测试：级别集合含 L1h/L2h；非 L3 级只接受 θ0 = 0（V49）；F-DES 的 κ(L1h/L2h) = 0.94；
L1h/L2h 不计 L3；不依赖 hidden.scoring.levels；判分不读 conventions。替身 evaluate，不仿真（最后一项为真实 L1h 慢测试）。"""
import copy
import math
import os

import pytest

from verifiers.generated_v6 import robust_score, score
from .conftest import tun_metrics, des_point, seal

GOOD = {'F-TUN': {'gains': {'kp_speed_a_per_rad_s': 1.0}}, 'F-DES': {'vdc_v': 200.0}}
NEW = ('L1h', 'L2h')


def good(family, est_task):
    return {'parameters': dict(est_task['hidden']['plant'])} if family == 'F-EST' else GOOD[family]


@pytest.mark.parametrize('level', NEW)
@pytest.mark.parametrize('family', ['F-TUN', 'F-DES', 'F-EST'])
def test_new_levels_accepted_and_passed_through(level, family, tun_task, des_task, est_task, fake):
    task = {'F-TUN': tun_task, 'F-DES': des_task, 'F-EST': est_task}[family]
    fake.default = tun_metrics() if family == 'F-TUN' else des_point(level=level)
    r = score(task, good(family, est_task), level)
    assert r['status'] == 'ok' and r['level'] == level and r['l3_calls'] == 0
    if family == 'F-EST':
        assert fake.calls == [] and r['passed']
    else:
        assert fake.calls and all(c['level'] == level and c['theta0'] == 0 for c in fake.calls)


@pytest.mark.parametrize('level', ['L1', 'L2', 'L1h', 'L2h'])
@pytest.mark.parametrize('theta0', [0.08726646259971646, -1e-300, 5e-324, 1, 3.14])
@pytest.mark.parametrize('family', ['F-TUN', 'F-DES', 'F-EST'])
def test_nonzero_theta_rejected_for_non_l3(level, theta0, family, tun_task, des_task, est_task, fake):
    task = {'F-TUN': tun_task, 'F-DES': des_task, 'F-EST': est_task}[family]
    r = score(task, good(family, est_task), level, theta0)
    assert r['status'] == 'rejected_input' and r['failure_reasons'] == ['rejected_input'] and r['l3_calls'] == 0
    assert r['margin'] == -1 and r['u_min'] is None and fake.calls == []


@pytest.mark.parametrize('theta0', [0, 0.0, -0.0])
def test_zero_theta_variants_accepted_for_l1h(theta0, tun_task, fake):
    fake.default = tun_metrics()
    r = score(tun_task, GOOD['F-TUN'], 'L1h', theta0)
    assert r['status'] == 'ok' and len(fake.calls) == 1


@pytest.mark.parametrize('level', ['l1h', 'L1H', 'L3h', 'L0', ' L1h', 'L1h ', b'L1h', None, 1])
def test_unknown_level_names_rejected(level, tun_task, fake):
    r = score(tun_task, GOOD['F-TUN'], level)
    assert r['status'] == 'rejected_input' and fake.calls == []


def test_l1h_l3_call_true_from_env_is_still_counted_literally(tun_task, fake):
    """§7：l3_calls = evaluate 返回 l3_call=true 的次数。替身对 L1h 返回 false（真实环境恒 false）→ 0。"""
    fake.default = tun_metrics()
    assert score(tun_task, GOOD['F-TUN'], 'L1h')['l3_calls'] == 0
    assert score(tun_task, GOOD['F-TUN'], 'L2h')['l3_calls'] == 0


@pytest.mark.parametrize('level,kappa', [('L1', 1.0), ('L2', .94), ('L3', .94), ('L1h', .94), ('L2h', .94)])
def test_des_kappa_by_level(level, kappa, des_task, fake):
    """§3.2：V̂ = √3/κ_L·|v̄|·max(1,|n*|/|n̄|)。替身给出 |v| = 190·0.94/√3；L1 的 κ=1 时 V̂ = 190·0.94。"""
    def spec(plant, scenario, submission, lvl, theta0, trace):
        pt = des_point(feasible=scenario['vdc_v'] >= 195, vhat=190.0, level='L3')
        return pt
    fake.default = spec
    r = score(des_task, {'vdc_v': 200.0}, level)
    assert r['des_vhat'] == pytest.approx(190.0 * 0.94 / kappa, rel=1e-12)


def test_scoring_levels_field_not_used(tun_task, des_task, fake):
    """hidden.scoring.levels 是信息性字段：删除、改成任意值都不影响判分（hidden 不进 public 摘要）。"""
    fake.default = tun_metrics()
    a = score(tun_task, GOOD['F-TUN'], 'L1h')
    for v in (None, [], ['L1', 'L2', 'L3'], 'garbage', ['L1h']):
        t = copy.deepcopy(tun_task); t['hidden']['scoring']['levels'] = v
        b = score(t, GOOD['F-TUN'], 'L1h')
        assert {k: b[k] for k in ('passed', 'u_min', 'status', 'failure_reasons')} == {k: a[k] for k in ('passed', 'u_min', 'status', 'failure_reasons')}
    t = copy.deepcopy(tun_task); t['hidden']['scoring'].pop('levels', None)
    assert score(t, GOOD['F-TUN'], 'L1h')['u_min'] == a['u_min']


def test_conventions_not_read(tun_task, fake):
    fake.default = tun_metrics()
    a = score(tun_task, GOOD['F-TUN'], 'L1h')
    for v in ('', '任意文字', None):
        t = copy.deepcopy(tun_task); t['public']['conventions'] = v; seal(t)
        assert score(t, GOOD['F-TUN'], 'L1h')['u_min'] == a['u_min']
    t = copy.deepcopy(tun_task); del t['public']['conventions']; seal(t)
    assert score(t, GOOD['F-TUN'], 'L1h')['u_min'] == a['u_min']


def test_robust_still_l3_only(tun_task, fake):
    fake.default = tun_metrics()
    r = robust_score(tun_task, GOOD['F-TUN'])
    assert all(c['level'] == 'L3' for c in fake.calls) and r['l3_calls'] == 3


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get('R2_RUNTIME_DIR'), reason='需要 R2_RUNTIME_DIR（树副本）')
def test_real_l1h_l2h_smoke():
    """真实 L1h/L2h（env/fidelity_v2，经 runtime.evaluate）：不计 L3、结果确定、与 L1 不同级别各自返回。"""
    from tasks.generators_v6 import tuning, common as G
    t = tuning.generate(G.sample_seeds('dev', 'F-TUN', 3, 1)[0], 3)
    sub = {'gains': dict(t['hidden']['reference']['gains'])}
    for lvl in ('L1h', 'L2h'):
        a = score(t, sub, lvl); b = score(t, sub, lvl)
        assert a['status'] == 'ok' and a['l3_calls'] == 0 and a['level'] == lvl
        assert a['u_min'] == b['u_min'] and a['passed'] == b['passed']
        assert score(t, sub, lvl, 0.1)['status'] == 'rejected_input'
