"""红队 H1 回归用例（第 3.2 版登记）：5 个"已知捷径"提交在固定密钥的 3 道 F-TUN 题上的稳健判定与平均 u（金值）。
这不是对正确性的断言，而是记录 F-TUN 现状：本分布与阈值下不读题/固定写法的提交稳健通过。
**F-TUN 重设计后这个测试应当变化**（金值失效时更新本文件并在规格 §12 记录）。判分规则本身不因此改动。"""
import pytest

from tasks.generators import common as v5c
from tasks.generators_v6 import GENERATORS, common as C, scoring as S, tuning
from conftest import needs_sim

KEY = b'H1-regression-fixed-test-key-32b'   # 固定测试密钥（32 字节），只用于本回归用例
SPEED = ('kp_speed_a_per_rad_s', 'ki_speed_a_per_rad')
CURRENT = ('kp_d_v_per_a', 'kp_q_v_per_a', 'ki_current_v_per_a_s', 'current_tracking_per_s')


def _clip(p, g):
    return {k: min(max(v, p['gain_bounds'][k][0]), p['gain_bounds'][k][1]) for k, v in g.items()}


def _mult(p, kp, ki, wc=1.0, nominal=None):
    g = tuning.classical_gains(nominal or p['nominal'])
    g['kp_speed_a_per_rad_s'] *= kp; g['ki_speed_a_per_rad'] *= ki
    for k in CURRENT:
        g[k] *= wc
    return _clip(p, g)


# 红队 adversarial/R2_v6/ 中的 5 个 H1 提交（公式与 notes/red_team/r2_v6/scripts/shortcut_tun.py 相同）
H1 = {
    'const_wc2': lambda p: {'gains': _mult(p, 1.2, 0.2, 2.0, dict(C.NOMINAL))},
    'const_detuned': lambda p: {'gains': _mult(p, 1.2, 0.5, 1.0, dict(C.NOMINAL))},
    'm1.2_0.2_wc2': lambda p: {'gains': _mult(p, 1.2, 0.2, 2.0)},
    'speedonly_detuned': lambda p: {'gains': {k: _mult(p, 1.2, 0.5)[k] for k in SPEED}},
    'm1.2_0.4': lambda p: {'gains': _mult(p, 1.2, 0.4)},
}
GOLDEN = {   # 2026-11-23 测得（第 3.2 版生成器）；键 (难度, 提交名) → (robust_passed, allpass_passed, round(u_mean, 6))
    (1, 'const_wc2'): (True, True, 1.744444), (1, 'const_detuned'): (True, True, 1.673334), (1, 'm1.2_0.2_wc2'): (True, True, 1.748889),
    (1, 'speedonly_detuned'): (True, True, 1.917778), (1, 'm1.2_0.4'): (True, True, 1.922601),
    (3, 'const_wc2'): (True, True, 3.235965), (3, 'const_detuned'): (True, False, 0.371253), (3, 'm1.2_0.2_wc2'): (True, True, 3.532629),
    (3, 'speedonly_detuned'): (True, True, 1.51035), (3, 'm1.2_0.4'): (True, True, 0.840944),
    (5, 'const_wc2'): (True, True, 3.155144), (5, 'const_detuned'): (True, True, 0.521255), (5, 'm1.2_0.2_wc2'): (True, True, 3.366243),
    (5, 'speedonly_detuned'): (True, True, 1.510132), (5, 'm1.2_0.4'): (True, True, 0.970347),
}


def _compute(monkeypatch, tmp_path, mode='legacy'):
    monkeypatch.setattr(v5c, 'reference_secret', lambda: KEY)
    monkeypatch.setenv('R2_CACHE_DIR', str(tmp_path))
    out = {}
    for d in (1, 3, 5):
        seed = C.sample_seeds('dev', 'F-TUN', d, 1)[0]
        t = tuning.generate(seed, d, mode=mode)   # legacy：旧分布（第 1–3.2 版）的金值；window：第 4 版默认分布
        for name, fn in H1.items():
            rr = S.robust_score(t, fn(t['public']))
            out[(d, name)] = (rr['robust_passed'], rr['allpass_passed'], None if rr['u_mean'] is None else round(rr['u_mean'], 6))
    return out


def test_const_wc2_matches_redteam_file():
    import json
    from pathlib import Path
    adv = json.loads((Path(__file__).resolve().parents[3] / 'adversarial/R2_v6/R2v6-adv-tun_const_wc2.json').read_text())
    p = {'gain_bounds': C.BOUNDS, 'nominal': dict(C.NOMINAL)}
    got = H1['const_wc2'](p)['gains']
    assert got == pytest.approx(adv['submission']['gains'], rel=1e-9)


@needs_sim
def test_h1_known_shortcuts_golden(monkeypatch, tmp_path):
    got = _compute(monkeypatch, tmp_path)
    assert set(got) == set(GOLDEN)
    for k, (rp, ap, u) in GOLDEN.items():
        g = got[k]
        assert (g[0], g[1]) == (rp, ap), k
        assert g[2] == pytest.approx(u, abs=1e-6), k


# 第 4 版 window 模式（设计草案 3）上同一组 H1 提交的金值：预期大面积不通过（V20）。
GOLDEN_WINDOW = {   # 2026-11-27 测得（第 4 版 window 模式，设计草案 3；notes/v6_designer/scripts/tun3_h1_golden.py）：15 个里稳健通过 1 个
    (1, 'const_wc2'): (True, True, 0.07883), (1, 'const_detuned'): (False, False, -1.455801), (1, 'm1.2_0.2_wc2'): (False, False, -10.156051),
    (1, 'speedonly_detuned'): (False, False, -9.698679), (1, 'm1.2_0.4'): (False, False, -9.961107),
    (3, 'const_wc2'): (False, False, -0.91718), (3, 'const_detuned'): (False, False, -2.407939), (3, 'm1.2_0.2_wc2'): (False, False, -0.831111),
    (3, 'speedonly_detuned'): (False, False, -0.843348), (3, 'm1.2_0.4'): (False, False, -0.96),
    (5, 'const_wc2'): (False, False, -0.093282), (5, 'const_detuned'): (False, False, -1.937203), (5, 'm1.2_0.2_wc2'): (False, False, -7.629157),
    (5, 'speedonly_detuned'): (False, False, -9.698175), (5, 'm1.2_0.4'): (False, False, -11.418968),
}


@needs_sim
def test_h1_known_shortcuts_golden_window(monkeypatch, tmp_path):
    got = _compute(monkeypatch, tmp_path, mode='window')
    assert set(got) == set(GOLDEN_WINDOW)
    for k, (rp, ap, u) in GOLDEN_WINDOW.items():
        g = got[k]
        assert (g[0], g[1]) == (rp, ap), k
        assert g[2] == pytest.approx(u, abs=1e-6), k
    assert sum(v[0] for v in GOLDEN_WINDOW.values()) <= 5     # 15 个（题, 提交）里稳健通过的不超过 5 个
