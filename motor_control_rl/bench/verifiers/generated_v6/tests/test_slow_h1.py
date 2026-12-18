"""H1 回归（规格 §8.6，第 3.2 版登记、第 4 版另登记 window 组）：用**本判卷器**独立重算 5 个已知捷径提交在固定测试密钥
3 道 F-TUN 题上的稳健判定与平均 u，与出题人登记的金值比对。提交公式按 `adversarial/R2_v6/` 的说明自写（经典解 = 规格 §8.6 / v5：
wc=900、wn=150、ζ=2、Kt=6ψf），不导入出题人基线或 scoring。真实 L3（约 3×(出题 + 15×3) 次 / 模式）。"""
import json
import os
from pathlib import Path

import pytest

from tasks.generators import common as v5c
from tasks.generators_v6 import common as G, tuning
from verifiers.generated_v6 import robust_score

pytestmark = pytest.mark.slow
if not os.environ.get('R2_RUNTIME_DIR'):
    pytest.skip('慢测试需在树副本中设置 R2_RUNTIME_DIR', allow_module_level=True)

KEY = b'H1-regression-fixed-test-key-32b'          # 规格 §8.6 所说的固定测试密钥（出题人 H1 回归用的同一把，非隐藏密钥）
CURRENT = ('kp_d_v_per_a', 'kp_q_v_per_a', 'ki_current_v_per_a_s', 'current_tracking_per_s')
SPEED = ('kp_speed_a_per_rad_s', 'ki_speed_a_per_rad')


def classical(nom):
    wc, wn, zeta = 900.0, 150.0, 2.0
    kt = 6 * nom['psi_f_wb']; J = nom['inertia_kgm2']
    return dict(kp_d_v_per_a=nom['ld_h'] * wc, kp_q_v_per_a=nom['lq_h'] * wc, ki_current_v_per_a_s=nom['rs_ohm'] * wc,
                current_tracking_per_s=wc, kp_speed_a_per_rad_s=2 * zeta * wn * J / kt, ki_speed_a_per_rad=wn ** 2 * J / kt,
                speed_tracking_per_s=wn)


def mult(public, kp, ki, wc=1.0, nominal=None):
    g = classical(nominal or public['nominal'])
    g['kp_speed_a_per_rad_s'] *= kp; g['ki_speed_a_per_rad'] *= ki
    for k in CURRENT:
        g[k] *= wc
    b = public['gain_bounds']
    return {k: min(max(v, b[k][0]), b[k][1]) for k, v in g.items()}


H1 = {
    'const_wc2': lambda p: {'gains': mult(p, 1.2, 0.2, 2.0, dict(G.NOMINAL))},
    'const_detuned': lambda p: {'gains': mult(p, 1.2, 0.5, 1.0, dict(G.NOMINAL))},
    'm1.2_0.2_wc2': lambda p: {'gains': mult(p, 1.2, 0.2, 2.0)},
    'speedonly_detuned': lambda p: {'gains': {k: mult(p, 1.2, 0.5)[k] for k in SPEED}},
    'm1.2_0.4': lambda p: {'gains': mult(p, 1.2, 0.4)},
}
# 出题人登记的金值（tasks/generators_v6/tests/test_v6_h1_regression.py）：(难度, 提交) → (robust_passed, allpass_passed, round(u_mean, 6))
GOLDEN_LEGACY = {
    (1, 'const_wc2'): (True, True, 1.744444), (1, 'const_detuned'): (True, True, 1.673334), (1, 'm1.2_0.2_wc2'): (True, True, 1.748889),
    (1, 'speedonly_detuned'): (True, True, 1.917778), (1, 'm1.2_0.4'): (True, True, 1.922601),
    (3, 'const_wc2'): (True, True, 3.235965), (3, 'const_detuned'): (True, False, 0.371253), (3, 'm1.2_0.2_wc2'): (True, True, 3.532629),
    (3, 'speedonly_detuned'): (True, True, 1.51035), (3, 'm1.2_0.4'): (True, True, 0.840944),
    (5, 'const_wc2'): (True, True, 3.155144), (5, 'const_detuned'): (True, True, 0.521255), (5, 'm1.2_0.2_wc2'): (True, True, 3.366243),
    (5, 'speedonly_detuned'): (True, True, 1.510132), (5, 'm1.2_0.4'): (True, True, 0.970347),
}
GOLDEN_WINDOW = {
    (1, 'const_wc2'): (True, True, 0.07883), (1, 'const_detuned'): (False, False, -1.455801), (1, 'm1.2_0.2_wc2'): (False, False, -10.156051),
    (1, 'speedonly_detuned'): (False, False, -9.698679), (1, 'm1.2_0.4'): (False, False, -9.961107),
    (3, 'const_wc2'): (False, False, -0.91718), (3, 'const_detuned'): (False, False, -2.407939), (3, 'm1.2_0.2_wc2'): (False, False, -0.831111),
    (3, 'speedonly_detuned'): (False, False, -0.843348), (3, 'm1.2_0.4'): (False, False, -0.96),
    (5, 'const_wc2'): (False, False, -0.093282), (5, 'const_detuned'): (False, False, -1.937203), (5, 'm1.2_0.2_wc2'): (False, False, -7.629157),
    (5, 'speedonly_detuned'): (False, False, -9.698175), (5, 'm1.2_0.4'): (False, False, -11.418968),
}


def _compute(monkeypatch, tmp_path, mode):
    monkeypatch.setattr(v5c, 'reference_secret', lambda: KEY)
    monkeypatch.setenv('R2_CACHE_DIR', str(tmp_path))
    out = {}
    for d in (1, 3, 5):
        seed = G.sample_seeds('dev', 'F-TUN', d, 1)[0]
        t = tuning.generate(seed, d, mode=mode)
        assert t['public'].get('tuning_mode') == mode
        for name, fn in H1.items():
            rr = robust_score(t, fn(t['public']))
            out[(d, name)] = (rr['robust_passed'], rr['allpass_passed'], None if rr['u_mean'] is None else round(rr['u_mean'], 6))
    dump = os.environ.get('V6VER_H1_DUMP')
    if dump:
        Path(dump).write_text(json.dumps({f'{mode}|{d}|{n}': v for (d, n), v in out.items()}, ensure_ascii=False, indent=1))
    return out


def test_const_wc2_formula_matches_redteam_file():
    adv = json.loads((Path(__file__).resolve().parents[3] / 'adversarial/R2_v6/R2v6-adv-tun_const_wc2.json').read_text())
    got = H1['const_wc2']({'gain_bounds': G.BOUNDS, 'nominal': dict(G.NOMINAL)})['gains']
    assert got == pytest.approx(adv['submission']['gains'], rel=1e-12)


@pytest.mark.parametrize('mode,golden', [('legacy', GOLDEN_LEGACY), ('window', GOLDEN_WINDOW)])
def test_h1_golden_recomputed_independently(mode, golden, monkeypatch, tmp_path):
    got = _compute(monkeypatch, tmp_path, mode)
    assert set(got) == set(golden)
    for k, (rp, ap, u) in golden.items():
        assert (got[k][0], got[k][1]) == (rp, ap), k
        assert got[k][2] == pytest.approx(u, abs=1e-6), k
    if mode == 'window':
        assert sum(v[0] for v in got.values()) == 1        # 出题人报告：新题上 1/15 稳健通过
