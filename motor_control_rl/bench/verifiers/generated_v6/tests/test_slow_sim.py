"""真实 L3 仿真的慢测试（mark slow）。必须在树副本里运行：R2_RUNTIME_DIR 指到副本内目录，R2_CACHE_DIR/R2_SECRET_PATH 指到临时目录。
提交由判卷人自己的 PI 设计与扰动构造，不导入出题人基线。"""
import math
import os

import pytest

from tasks.generators_v6 import tuning, design, estimation, common as G
from verifiers.generated_v6 import robust_score, score, shift_score, est

pytestmark = pytest.mark.slow
if not os.environ.get('R2_RUNTIME_DIR'):
    pytest.skip('慢测试需在树副本中设置 R2_RUNTIME_DIR', allow_module_level=True)


def my_gains(nominal, wc=1000.0, wn=120.0, zeta=0.9):
    """判卷人自己的 PI 设计（电流环零极点对消 + 速度环二阶配置）。"""
    kt = 1.5 * nominal['pole_pairs'] * nominal['psi_f_wb']
    J = nominal['inertia_kgm2']
    g = dict(kp_d_v_per_a=nominal['ld_h'] * wc, kp_q_v_per_a=nominal['lq_h'] * wc, ki_current_v_per_a_s=nominal['rs_ohm'] * wc,
             current_tracking_per_s=wc, kp_speed_a_per_rad_s=2 * zeta * wn * J / kt, ki_speed_a_per_rad=wn ** 2 * J / kt,
             speed_tracking_per_s=wn)
    return {k: round(v, 9) for k, v in g.items()}


def strip(r):
    return {k: v for k, v in r.items() if k != 'evaluations'}


@pytest.fixture(scope='module')
def tun_task():
    return tuning.generate(G.sample_seeds('dev', 'F-TUN', 2, 1)[0], 2)


@pytest.fixture(scope='module')
def des_task():
    return design.generate(G.sample_seeds('dev', 'F-DES', 3, 1)[0], 3)


@pytest.fixture(scope='module')
def est_task():
    return estimation.generate(G.sample_seeds('dev', 'F-EST', 3, 1)[0], 3)


def test_tun_robust_real(tun_task):
    sub = {'gains': my_gains(tun_task['public']['nominal'])}
    rob = robust_score(tun_task, sub)
    assert rob['l3_calls'] == 3 and [r['theta0_rad'] for r in rob['per_angle']] == tun_task['public']['robust_acceptance']['initial_mechanical_angles_rad']
    assert all(r['status'] == 'ok' and r['u_min'] is not None for r in rob['per_angle'])
    assert rob['u_mean'] == pytest.approx(sum(r['u_min'] for r in rob['per_angle']) / 3, rel=1e-15)
    again = robust_score(tun_task, sub)                     # 仿真逐位确定 → 判分逐位确定
    assert [strip(r) for r in again['per_angle']] == [strip(r) for r in rob['per_angle']]
    single = score(tun_task, sub, 'L3', 0.0)
    assert strip(single) == strip(rob['single'])


def test_tun_theta0_matches_v5_verifier(tun_task):
    """§0：θ0=0 单角度 passed 与 v5 语义相同（用冻结的 v5 判卷器对同一题、同一提交比对）。"""
    from verifiers.generated import tun as v5tun
    nominal = tun_task['public']['nominal']
    for sub in ({'gains': my_gains(nominal)}, {'gains': my_gains(nominal, wn=200, zeta=0.6)}, {'gains': {'kp_speed_a_per_rad_s': 0.3}}):
        for level in ('L1', 'L3'):
            mine = score(tun_task, sub, level)
            v5 = v5tun.score(tun_task, sub, level)
            assert mine['passed'] == v5['passed'], (sub, level)


def test_tun_shift_real(tun_task):
    sub = {'gains': my_gains(tun_task['public']['nominal'])}
    r = shift_score(tun_task, sub)
    assert r['l3_calls'] == 3 and set(r['shift_ratios']) == {'psi_f_wb', 'ld_h', 'lq_h'}


def test_des_real(des_task):
    p = des_task['public']
    rough = score(des_task, {'vdc_v': 400.0}, 'L3')
    assert rough['l3_calls'] == 2 and rough['des_vhat'] is not None
    vhat = rough['des_vhat']
    good = 2 * vhat / (2 - p['delta'])          # 窗口中点
    r = score(des_task, {'vdc_v': good}, 'L3')
    rob = robust_score(des_task, {'vdc_v': good})
    assert strip(rob['single']) == strip(r) and rob['l3_calls'] == 2 and rob['robust_passed'] == r['passed']
    if r['passed']:
        assert r['u_min'] > 0
    low = score(des_task, {'vdc_v': max(10 / (1 - p['delta']) + 1, vhat * 0.8)}, 'L3')
    assert not low['passed'] and ('high_point_infeasible' in low['failure_reasons'] or 'physical_failure@V' in low['failure_reasons'])
    from verifiers.generated import des as v5des
    for V in (good, vhat * 0.8, vhat * 1.3):
        assert score(des_task, {'vdc_v': V}, 'L2')['passed'] == v5des.score(des_task, {'vdc_v': V}, 'L2')['passed']


def test_est_real(est_task):
    truth = est_task['hidden']['plant']
    r = robust_score(est_task, {'parameters': dict(truth)})
    assert r['robust_passed'] and r['l3_calls'] == 0 and r['u_mean'] == 1.0
    c = est.score(est_task, {'parameters': dict(truth)}, 'L3', consistency=True)
    assert c['l3_calls'] == 0 and c['consistency_l3_calls'] == 1 and c['consistency']['nrmse'] is not None


def test_reference_records_agree(tun_task, des_task):
    """生成器写在 hidden.reference.per_angle 的 u_min/passed（出题记录，黑盒输出）与本判卷器对同一参考解的结果一致。"""
    for task, sub in ((tun_task, {'gains': tun_task['hidden']['reference']['gains']}),
                      (des_task, {'vdc_v': des_task['hidden']['reference']['vdc_v']})):
        rob = robust_score(task, sub)
        for mine, rec in zip(rob['per_angle'], task['hidden']['reference']['per_angle']):
            assert mine['passed'] == rec['passed'] and mine['binding'] == rec['binding']
            assert math.isclose(mine['u_min'], rec['u_min'], rel_tol=1e-9, abs_tol=1e-12)
