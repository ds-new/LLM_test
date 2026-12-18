"""第 5 版（保真阶梯 v2，总控 V48–V52）：L1h/L2h 级别、θ0 规则、κ、题面 conventions、配置摘要清单。"""
import json
import math

import pytest

from tasks.generators_v6 import _guard as G, common as C, scoring as S, design
from conftest import needs_sim
from test_v6_scoring import TUN_PUBLIC, DES_PUBLIC, GOOD, _stub, fake_task


def test_levels_and_defaults():
    assert C.LEVELS == ('L1', 'L2', 'L3', 'L1h', 'L2h') and C.LO_LEVEL_DEFAULT == 'L1h' and C.THETA0_LEVELS == ('L3',)
    assert S.KAPPA == {'L1': 1.0, 'L2': 0.94, 'L3': 0.94, 'L1h': 0.94, 'L2h': 0.94}


def test_config_digest_lists_ladder_v2():
    assert 'env/fidelity_v2/__init__.py' in G.CONFIG_FILES and 'env/fidelity_v2/l1h_sim.c' in G.CONFIG_FILES


def test_conventions_describe_ladder_v2_and_match_source():
    import fidelity_v2 as F
    txt = C.CONVENTIONS
    assert C.LADDER_TEXT in txt and 'L1 指令模≤Vdc/√3，L2/L3≤0.94Vdc/√3；L3 含 1μs 死区、量化、多速率。' not in txt
    for kw in ('L1h', 'L2h', '0.94·Vdc/√3', '10 分频', 'IIR(α=0.25)', '不含开关纹波、死区与量化', '平均死区电压', '仅作对照', '下一周期生效'):
        assert kw in txt, kw
    # 与实现逐条对得上：级别集合、κ、IIR 系数与 10 分频、死区/量化只在 L3（L2h 只加死区）
    assert F.NEW_LEVELS == ('L1h', 'L2h') and F.KAPPA['L1h'] == F.KAPPA['L2h'] == 0.94
    doc = F.__doc__
    assert 'IIR(0.25)' in doc and '速度环 10 分频' in doc and '0.94 限幅' in doc and '去掉 PWM 开关纹波、死区、电流/母线 ADC 与编码器量化' in doc
    assert 'L2h = L1h + 平均死区电压模型' in doc
    assert F._flags('L1h', None) == 0 and F._flags('L2h', None) == 1      # 位 1 = 死区；量化位（2/4/8）默认都关
    # 三族共用同一段 conventions
    assert C.base('F-TUN', 1)['conventions'] == C.base('F-DES', 1)['conventions'] == C.base('F-EST', 1)['conventions'] == txt


@pytest.mark.parametrize('level', ['L1', 'L2', 'L1h', 'L2h'])
@pytest.mark.parametrize('th', [0.1, -1e-9, math.pi / 36])
def test_nonzero_theta0_rejected_below_l3(level, th, monkeypatch):
    monkeypatch.setattr(S.R, 'evaluate', lambda *a, **k: pytest.fail('非零 θ0 不得仿真'))
    for pub in (TUN_PUBLIC, DES_PUBLIC):
        r = S.score(fake_task(pub), {'gains': {'kp_d_v_per_a': 3.0}} if pub is TUN_PUBLIC else {'vdc_v': 300}, level, theta0=th)
        assert r['status'] == 'rejected_input' and r['l3_calls'] == 0 and not r['passed']


@pytest.mark.parametrize('level', ['L0', 'L4', 'l1h', 'L1H', '', None])
def test_unknown_level_rejected(level, monkeypatch):
    monkeypatch.setattr(S.R, 'evaluate', lambda *a, **k: pytest.fail('非法级别不得仿真'))
    r = S.score(fake_task(TUN_PUBLIC), {'gains': {'kp_d_v_per_a': 3.0}}, level)
    assert r['status'] == 'rejected_input' and r['l3_calls'] == 0


@pytest.mark.parametrize('level', ['L1h', 'L2h'])
def test_l1h_dispatch_same_formula(level, monkeypatch):
    seen = []
    def ev(plant, scenario, submission, lv, **k):
        seen.append(lv); return _stub(GOOD)(plant, scenario, submission, lv, **k)
    monkeypatch.setattr(S.R, 'evaluate', ev)
    a = S.score(fake_task(TUN_PUBLIC), {'gains': {'kp_d_v_per_a': 3.0}}, level)
    b = S.score(fake_task(TUN_PUBLIC), {'gains': {'kp_d_v_per_a': 3.0}}, 'L3')
    assert seen == [level, 'L3'] and a['level'] == level
    assert (a['passed'], a['u_min'], a['binding'], a['failure_reasons']) == (b['passed'], b['u_min'], b['binding'], b['failure_reasons'])


@needs_sim
def test_runtime_l1h_real():
    from tasks.generators_v6 import runtime as R, tuning
    p = TUN_PUBLIC; s = dict(vdc_v=400, target_speed_rpm=700.0, ramp_s=.15, load_torque_nm=0.0, load_time_s=.4, duration_s=.8,
                            iq_reference_limit_a=18, deadtime_s=1e-6, max_step_s=2e-6)
    g = {'gains': {**p['default_gains'], **tuning.classical_gains(dict(C.NOMINAL))}}
    for lv in ('L1h', 'L2h'):
        r = R.evaluate(dict(C.NOMINAL), s, g, lv)
        assert r['status'] == 'ok' and r['l3_call'] is False and r['theta0_rad'] == 0.0 and isinstance(r['metrics']['overshoot_percent'], float)
        with pytest.raises(ValueError):
            R.evaluate(dict(C.NOMINAL), s, g, lv, theta0=0.1)
        tr = R.evaluate(dict(C.NOMINAL), s, g, lv, trace=True)
        assert set(tr['series']) == {'time_s', *R.SERIES}


@needs_sim
def test_score_l1h_on_generated_tasks():
    from tasks.generators_v6 import GENERATORS
    t = GENERATORS['F-TUN'](C.sample_seeds('dev', 'F-TUN', 3, 1)[0], 3)
    r = S.score(t, {'gains': t['hidden']['reference']['gains']}, 'L1h')
    assert r['status'] == 'ok' and r['l3_calls'] == 0 and r['u_min'] is not None and r['level'] == 'L1h'
    d = GENERATORS['F-DES'](C.sample_seeds('dev', 'F-DES', 2, 1)[0], 2)
    r = S.score(d, {'vdc_v': d['hidden']['reference']['vdc_v']}, 'L1h')
    assert r['l3_calls'] == 0 and r['status'] == 'ok' and r['des_vhat'] is not None and r['des_vhat'] > 0
