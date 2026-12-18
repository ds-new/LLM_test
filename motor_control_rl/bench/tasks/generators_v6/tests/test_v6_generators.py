"""v6 生成器：确定性、schema、保护带记录可复核、题面不泄漏、基线只读 public。需要仿真。"""
import json
from pathlib import Path

import jsonschema
import pytest

from tasks.generators_v6 import GENERATORS, common as C, scoring as S
from tasks.generators_v6.baselines import BASELINES, classical
from conftest import needs_sim

SCHEMA = json.loads((Path(__file__).resolve().parents[1] / 'schema_r2_v6.json').read_text())
CASES = [('F-TUN', 2), ('F-TUN', 5), ('F-DES', 1), ('F-DES', 4), ('F-EST', 3)]


@needs_sim
@pytest.mark.parametrize('family,d', CASES)
def test_deterministic_schema_and_no_leak(family, d):
    seed = C.sample_seeds('dev', family, d, 1)[0]
    a = GENERATORS[family](seed, d)
    b = GENERATORS[family](seed, d, use_cache=False)
    assert C.dumps(a) == C.dumps(b)
    # 首次生成与读缓存的对象连键顺序都相同（依赖键顺序的基线才可复现）
    c = GENERATORS[family](seed, d)
    assert json.dumps(a) == json.dumps(b) == json.dumps(c)
    jsonschema.Draft202012Validator(SCHEMA).validate(a)
    text = C.dumps(a['public'])
    assert str(seed) not in text and '"attempt' not in text and '"generation"' not in text and '"reference"' not in text
    assert a['public']['version'] == C.VERSION and a['public']['hidden_data'].startswith('trusted://r2v6/')
    if family != 'F-EST':
        assert a['public']['robust_acceptance']['initial_mechanical_angles_rad'] == C.family_angles(family)


@needs_sim
@pytest.mark.parametrize('family,d', [c for c in CASES if c[0] != 'F-EST'])
def test_guard_reference_recheck(family, d):
    seed = C.sample_seeds('dev', family, d, 2)[1]
    t = GENERATORS[family](seed, d)
    ref = t['hidden']['reference']; gen = t['hidden']['generation']
    assert 1 <= gen['attempts'] <= C.MAX_ATTEMPTS and gen['k'] == C.K_BY_FAMILY[family]
    sub = {'gains': ref['gains']} if family == 'F-TUN' else {'vdc_v': ref['vdc_v']}
    rr = S.robust_score(t, sub)
    assert rr['robust_passed'] and rr['allpass_passed'] and all(r['u_min'] >= C.GUARD_UNITS for r in rr['per_angle'])
    assert rr['l3_calls'] == (3 if family == 'F-TUN' else 2)
    sh = S.shift_score(t, sub)
    assert sh['l3_calls'] == rr['l3_calls'] and len(sh['per_angle']) == len(rr['per_angle'])


@needs_sim
def test_classical_mode_is_available():
    seed = C.sample_seeds('dev', 'F-DES', 1, 1)[0]
    t = GENERATORS['F-DES'](seed, 1, mode='classical')
    assert t['hidden']['reference']['name'] == 'classical' and t['hidden']['generation']['reference_mode'] == 'classical'


@needs_sim
def test_baselines_read_only_public():
    seed = C.sample_seeds('dev', 'F-TUN', 3, 1)[0]
    t = GENERATORS['F-TUN'](seed, 3)
    pub = json.loads(json.dumps(t['public']))
    assert {'classical', 'linear', 'detuned', 'default', 'random'} == set(BASELINES)
    for name, fn in BASELINES.items():
        out = fn(pub, 0) if name in ('default', 'random') else fn(pub)
        assert set(out) == {'gains'}
    assert pub == t['public']   # 不修改输入
    assert classical(pub)['gains']['current_tracking_per_s'] == 900


# ---------------- 第 4 版 window 模式（草案 3 定稿）----------------
def test_window_bounds_and_interior_static():
    from tasks.generators_v6 import tuning
    wb = C.TUN_WINDOW_BOUNDS
    assert set(wb) == set(C.BOUNDS) and tuning.W_BOUNDS is wb
    assert all(wb[k][0] == C.BOUNDS[k][0] and wb[k][1] >= C.BOUNDS[k][1] for k in wb)
    assert wb['kp_speed_a_per_rad_s'] == [0, 1000] and wb['ki_speed_a_per_rad'] == [0, 200000]
    assert C.BOUNDS['kp_speed_a_per_rad_s'] == [0, 40]          # legacy 与其他族不变
    nom = dict(C.NOMINAL)
    g = tuning.window_design(nom, 150, 2.0)
    assert tuning._interior(g) and g['kp_speed_a_per_rad_s'] == pytest.approx(4 * 150 * nom['inertia_kgm2'] / (6 * nom['psi_f_wb']))
    big = tuning.window_design(dict(nom, inertia_kgm2=nom['inertia_kgm2'] * 400), 330, 2.5)    # 被截到框上 → 非内点，不能作见证
    assert big['kp_speed_a_per_rad_s'] == 1000 and not tuning._interior(big)
    assert 0.2 <= tuning.ACCEL_FRACTION[0] < tuning.ACCEL_FRACTION[1] <= 0.8 and tuning.LOAD_FRACTION == 0.5 and tuning.PEAK_HEADROOM == 0.95


@needs_sim
@pytest.mark.parametrize('d', [1, 4])
def test_window_task_properties(d):
    from tasks.generators_v6 import tuning
    seed = C.sample_seeds('dev', 'F-TUN', d, 1)[0]
    t = GENERATORS['F-TUN'](seed, d)
    p = t['public']; s = p['scenario']; n = p['nominal']; h = t['hidden']
    assert p['tuning_mode'] == 'window' and p['gain_bounds'] == C.TUN_WINDOW_BOUNDS
    assert p['margin']['graded'] == list(tuning.WINDOW_GRADED)
    kt = 6 * n['psi_f_wb']
    assert 10 <= s['iq_reference_limit_a'] <= 18 and abs(s['load_torque_nm']) <= tuning.LOAD_FRACTION * kt * s['iq_reference_limit_a'] + 1e-12
    assert 0.03 <= s['ramp_s'] <= tuning.RAMP_MAX and s['duration_s'] == 0.8
    assert 0.5 * 0.0104 * 0.999 <= n['inertia_kgm2'] <= 20 * 0.0104 * 1.001
    # 见证在框内、峰值上限低于钳位、每角 u ≥ slack ≥ 1
    assert tuning._interior(h['reference']['gains'])
    assert p['limits']['peak_sampled_current_vector_a'] <= tuning.PEAK_HEADROOM * s['iq_reference_limit_a'] + 1e-3
    assert len(h['reference']['per_angle']) == 3 and all(a['passed'] and a['u_min'] >= C.GUARD_UNITS for a in h['reference']['per_angle'])
    assert h['generation']['slack'] == tuning.W_SLACK[d - 1]


def test_v28_settling_limit_below_duration_static():
    """V14 的前提：调节时间上限 < 记录时长。legacy 阈值表静态检查；window 模式由生成器显式检查（见下一项与 tuning.py）。"""
    from tasks.generators_v6 import tuning
    assert max(tuning.LIMITS['settling_time_s']) < 0.8
    src = (Path(__file__).resolve().parents[1] / 'tuning.py').read_text()
    assert src.count("raise AssertionError('settling_time_s 上限必须 < duration_s（V14 前提）')") == 2


@needs_sim
def test_v28_window_settling_limit_below_duration():
    seed = C.sample_seeds('dev', 'F-TUN', 2, 1)[0]
    t = GENERATORS['F-TUN'](seed, 2)
    assert t['public']['limits']['settling_time_s'] < t['public']['scenario']['duration_s']
